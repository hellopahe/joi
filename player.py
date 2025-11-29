import threading
import numpy as np
import sounddevice as sd

from debug import log, is_debug


class Player:
    def __init__(self, sample_rate=24000, buffer_size=1024, on_code_change=None):
        self.sample_rate = sample_rate
        self.buffer_size = buffer_size
        self.code = 0
        self.running = False
        self.paused = threading.Event()
        self.on_code_change = on_code_change
        self.received_count = 0
        self.played_samples = 0
        self.stream = None
        self.audio_buffer = np.array([], dtype=np.float32)
        self.buffer_lock = threading.Lock()

    def _set_code(self, new_code):
        old_code = self.code
        if old_code != new_code:
            self.code = new_code
            if self.on_code_change:
                threading.Thread(target=self.on_code_change, args=(old_code, new_code)).start()

    def _audio_callback(self, outdata, frames, time_info, status):
        with self.buffer_lock:
            if self.paused.is_set() or len(self.audio_buffer) == 0:
                outdata.fill(0)
                self._set_code(0)
                return
            
            self._set_code(1)
            n = min(frames, len(self.audio_buffer))
            outdata[:n, 0] = self.audio_buffer[:n]
            outdata[n:, 0] = 0
            self.audio_buffer = self.audio_buffer[n:]
            self.played_samples += n

    def start(self):
        if self.running:
            return
        self.running = True
        self.paused.clear()
        self.received_count = 0
        self.played_samples = 0
        with self.buffer_lock:
            self.audio_buffer = np.array([], dtype=np.float32)
        
        self.stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype='float32',
            callback=self._audio_callback,
            blocksize=self.buffer_size,
        )
        self.stream.start()
        log("PLAYER", "Started (streaming mode)")

    def stop(self):
        self.running = False
        self.paused.set()
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        log("PLAYER", "Stopped")

    def pause(self):
        self.paused.set()
        self.clear_buffer()

    def resume(self):
        self.paused.clear()

    def put(self, audio_data):
        if self.paused.is_set():
            self.paused.clear()
        self.received_count += 1
        
        audio_f32 = audio_data.astype(np.float32)
        
        with self.buffer_lock:
            self.audio_buffer = np.concatenate([self.audio_buffer, audio_f32])
            buffer_duration = len(self.audio_buffer) / self.sample_rate
        
        if is_debug():
            chunk_duration = len(audio_data) / self.sample_rate
            log("PLAYER", f"Received chunk #{self.received_count}: {len(audio_data)} samples ({chunk_duration:.3f}s), buffer: {buffer_duration:.2f}s")

    def clear_buffer(self):
        with self.buffer_lock:
            self.audio_buffer = np.array([], dtype=np.float32)

    def get_code(self):
        return self.code
