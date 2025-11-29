import threading
import time
import queue
import argparse
import shutil
import os
import numpy as np

from recorder import Recorder
from player import Player
from engine import InferenceEngine
from gui.webui import start_webui_thread
from debug import set_debug, log, is_debug

MODEL_PATH = "bocciDeRock/mlx_qwen3_omni_4bit"
SESSION_DIR = "/tmp/joi_session"

PLAYER_SAMPLE_RATE = 24000
PLAYER_BUFFER_SIZE = 1024

RECORDER_SAMPLE_RATE = 16000
RECORDER_CHUNK_DURATION = 0.1
RECORDER_MAX_BUFFER_DURATION = 300
RECORDER_TX_ACTIVE_THRESHOLD = 0.02
RECORDER_TX_ACTIVE_DURATION = 0.8
RECORDER_TX_INACTIVE_THRESHOLD = 0.01
RECORDER_TX_INACTIVE_DURATION = 1.5

SPEAKER = "Ethan"
THINKER_MAX_NEW_TOKENS = 2048
THINKER_TEMPERATURE = 0.9
THINKER_TOP_P = 0.9
THINKER_REPETITION_PENALTY = 1.0
THINKER_REPETITION_CONTEXT_SIZE = 64
TALKER_MAX_NEW_TOKENS = 2048
TALKER_TEMPERATURE = 0.9
TALKER_TOP_P = 1.0
CHUNK_SIZE = 50
INITIAL_CHUNK_SIZE = 25


class Client:
    def __init__(self, model_path=MODEL_PATH, debug=False):
        set_debug(debug)
        self.model_path = model_path
        self.code = -1
        self.history = []
        self.lock = threading.Lock()
        self.running = False
        self.audio_counter = 0
        
        self._init_session_dir()
        
        self.recorder = Recorder(
            sample_rate=RECORDER_SAMPLE_RATE,
            chunk_duration=RECORDER_CHUNK_DURATION,
            max_buffer_duration=RECORDER_MAX_BUFFER_DURATION,
            tx_active_threshold=RECORDER_TX_ACTIVE_THRESHOLD,
            tx_active_duration=RECORDER_TX_ACTIVE_DURATION,
            tx_inactive_threshold=RECORDER_TX_INACTIVE_THRESHOLD,
            tx_inactive_duration=RECORDER_TX_INACTIVE_DURATION,
            on_code_change=self._on_recorder_change,
            on_audio_saved=self._on_audio_saved,
            get_audio_path=self._get_next_audio_path
        )
        self.player = Player(
            sample_rate=PLAYER_SAMPLE_RATE,
            buffer_size=PLAYER_BUFFER_SIZE,
            on_code_change=self._on_player_change
        )
        self.engine = InferenceEngine(model_path=self.model_path, sample_rate=PLAYER_SAMPLE_RATE)
        
        self.webui_thread = None
        self.chunk_received_count = 0

    def _init_session_dir(self):
        if os.path.exists(SESSION_DIR):
            shutil.rmtree(SESSION_DIR)
        os.makedirs(SESSION_DIR, exist_ok=True)
        self.audio_counter = 0

    def _get_next_audio_path(self):
        self.audio_counter += 1
        return os.path.join(SESSION_DIR, f"user_{self.audio_counter:03d}.wav")

    def _get_gui_state(self):
        return {
            "code": self.code,
            "volume": self._get_volume(),
            "ts": time.time()
        }

    def _get_volume(self):
        if self.code == 0:
            with self.recorder.lock:
                buf = self.recorder.tx_buffer
                if len(buf) > 1600:
                    rms = np.sqrt(np.mean(buf[-1600:] ** 2))
                    return float(min(1.0, rms * 15))
        elif self.code == 2:
            with self.player.buffer_lock:
                buf = self.player.audio_buffer
                if len(buf) > 2400:
                    rms = np.sqrt(np.mean(buf[:2400] ** 2))
                    return float(min(1.0, rms * 8))
        return 0.0

    def _set_code(self, new_code):
        old_code = self.code
        if old_code != new_code:
            log("CLIENT", f"{old_code} -> {new_code}")
            self.code = new_code
            self._on_code_change(old_code, new_code)

    def _on_code_change(self, old_code, new_code):
        if new_code == 0:
            self.player.clear_buffer()
            self.player.pause()
            self.engine.abort()

    def _on_recorder_change(self, old_code, new_code):
        log("RECORDER", f"{old_code} -> {new_code}")
        if new_code == 1:
            self.player.clear_buffer()
            self.player.pause()
            self.engine.abort()
        self._update_client_code()

    def _on_player_change(self, old_code, new_code):
        log("PLAYER", f"{old_code} -> {new_code}")
        self._update_client_code()

    def _on_audio_saved(self, audio_path):
        log("CLIENT", f"Audio saved: {audio_path}")
        threading.Thread(target=self._process_audio, args=(audio_path,), daemon=True).start()

    def _update_client_code(self):
        recorder_code = self.recorder.get_code()
        player_code = self.player.get_code()
        engine_busy = self.engine.is_busy()
        
        with self.lock:
            if player_code == 1:
                self._set_code(2)
            elif recorder_code == 1:
                self._set_code(0)
            elif recorder_code == 0 and engine_busy and player_code == 0:
                self._set_code(1)
            elif not engine_busy and recorder_code == 0 and player_code == 0:
                self._set_code(-1)

    def _monitor_status(self):
        while self.running:
            rc = self.recorder.get_code()
            pc = self.player.get_code()
            eb = self.engine.is_busy()
            log("STATUS", f"client={self.code} engine={eb} recorder={rc} player={pc}")
            time.sleep(0.5)

    def _process_audio(self, audio_path):
        self.chunk_received_count = 0
        
        messages = []
        for m in self.history:
            if m["role"] == "assistant":
                cleaned_content = []
                for c in m["content"]:
                    if c.get("type") == "text":
                        cleaned_content.append({"type": "text", "text": c.get("text", "").replace("<|im_end|>", "")})
                    else:
                        cleaned_content.append(c)
                messages.append({"role": "assistant", "content": cleaned_content})
            else:
                messages.append(m)
        messages.append({"role": "user", "content": [{"type": "audio", "audio": audio_path}]})
        
        gen_config = {
            "speaker": SPEAKER,
            "thinker_max_new_tokens": THINKER_MAX_NEW_TOKENS,
            "thinker_temperature": THINKER_TEMPERATURE,
            "thinker_top_p": THINKER_TOP_P,
            "thinker_repetition_penalty": THINKER_REPETITION_PENALTY,
            "thinker_repetition_context_size": THINKER_REPETITION_CONTEXT_SIZE,
            "talker_max_new_tokens": TALKER_MAX_NEW_TOKENS,
            "talker_temperature": TALKER_TEMPERATURE,
            "talker_top_p": TALKER_TOP_P,
            "chunk_size": CHUNK_SIZE,
            "initial_chunk_size": INITIAL_CHUNK_SIZE,
        }

        log("CLIENT", "========== PROCESSING ==========")
        log("CLIENT", f"History ({len(messages)} messages):")
        if is_debug():
            for i, m in enumerate(messages):
                print(f"  [{i}] {m['role']}:")
                for c in m["content"]:
                    if c.get("type") == "text":
                        print(f"       text: {c.get('text', '')}")
                    elif c.get("type") == "audio":
                        print(f"       audio: {c.get('audio', '')}")
            print(f"[CLIENT] =========================================")
        
        output_queue = queue.Queue()
        gen_thread = threading.Thread(
            target=self.engine.generate,
            args=(messages, output_queue),
            kwargs=gen_config,
            daemon=True
        )
        gen_thread.start()
        self._update_client_code()
        
        assistant_text = ""
        interrupted = False
        
        while True:
            if self.code == 0:
                interrupted = True
                self.engine.abort()
                break
            
            try:
                item = output_queue.get(timeout=0.1)
            except queue.Empty:
                if not gen_thread.is_alive() and output_queue.empty():
                    break
                continue
            
            if item is None:
                break
            
            event_type, data = item
            if event_type == "text":
                assistant_text = data
                log("CLIENT", f"Text: {assistant_text[-50:]}")
            elif event_type == "audio":
                self.chunk_received_count += 1
                log("CLIENT", f"Audio #{self.chunk_received_count}: {len(data)} samples")
                self.player.put(data)
        
        gen_thread.join(timeout=1.0)
        
        if assistant_text:
            self.history.append({"role": "user", "content": [{"type": "audio", "audio": audio_path}]})
            self.history.append({"role": "assistant", "content": [{"type": "text", "text": assistant_text}]})
            status = "partial (interrupted)" if interrupted else "complete"
            log("CLIENT", f"Added to history ({status}): {assistant_text[:80]}...")
        
        log("CLIENT", f"Stream ended, {self.chunk_received_count} audio chunks")
        self._update_client_code()

    def start(self):
        if self.running:
            return
        self.running = True
        log("CLIENT", "Loading model...")
        self.engine.load_model()
        self.player.start()
        self.recorder.start()
        self.webui_thread = start_webui_thread(self._get_gui_state)
        print("[CLIENT] WebUI started at http://127.0.0.1:5001")
        threading.Thread(target=self._monitor_status, daemon=True).start()
        print("[CLIENT] Started. Listening...")

    def stop(self):
        self.running = False
        self.recorder.stop()
        self.player.stop()
        print("[CLIENT] Stopped.")

    def clear_history(self):
        self.history = []
        self._init_session_dir()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=MODEL_PATH)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    
    client = Client(model_path=args.model, debug=args.debug)
    client.start()
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        client.stop()


if __name__ == "__main__":
    main()
