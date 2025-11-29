import threading
import numpy as np
import sounddevice as sd
import soundfile as sf


class Recorder:
    def __init__(
        self,
        sample_rate=16000,
        chunk_duration=0.1,
        max_buffer_duration=300,
        tx_active_threshold=0.02,
        tx_active_duration=0.8,
        tx_inactive_threshold=0.01,
        tx_inactive_duration=1.5,
        on_code_change=None,
        on_audio_saved=None,
        get_audio_path=None
    ):
        self.sample_rate = sample_rate
        self.chunk_size = int(sample_rate * chunk_duration)
        self.max_buffer_size = int(sample_rate * max_buffer_duration)
        self.tx_active_threshold = tx_active_threshold
        self.tx_active_duration = tx_active_duration
        self.tx_inactive_threshold = tx_inactive_threshold
        self.tx_inactive_duration = tx_inactive_duration
        
        self.code = 0
        self.tx_buffer = np.array([], dtype=np.float32)
        self.lock = threading.Lock()
        self.running = False
        self.stream = None
        self.on_code_change = on_code_change
        self.on_audio_saved = on_audio_saved
        self.get_audio_path = get_audio_path
        self.last_loud_time = 0.0
        self.current_time = 0.0

    def _audio_callback(self, indata, frames, time_info, status):
        audio = indata[:, 0].astype(np.float32)
        with self.lock:
            self.tx_buffer = np.concatenate([self.tx_buffer, audio])
            if len(self.tx_buffer) > self.max_buffer_size:
                self.tx_buffer = self.tx_buffer[-self.max_buffer_size:]
            self.current_time += len(audio) / self.sample_rate
            chunk_rms = self._get_rms(audio)
            if chunk_rms > self.tx_inactive_threshold:
                self.last_loud_time = self.current_time
            self._update_code()

    def _get_rms(self, audio):
        if len(audio) == 0:
            return 0.0
        return np.sqrt(np.mean(audio ** 2))

    def _check_sustained_silence(self):
        return (self.current_time - self.last_loud_time) >= self.tx_inactive_duration

    def _update_code(self):
        active_samples = int(self.sample_rate * self.tx_active_duration)
        old_code = self.code

        if self.code == 0:
            if len(self.tx_buffer) >= active_samples:
                recent = self.tx_buffer[-active_samples:]
                if self._get_rms(recent) > self.tx_active_threshold:
                    self.code = 1
                    self.tx_buffer = self.tx_buffer[-active_samples:]
                    self.last_loud_time = self.current_time
                    if self.on_code_change:
                        threading.Thread(target=self.on_code_change, args=(old_code, self.code)).start()
        else:
            if self._check_sustained_silence():
                inactive_samples = int(self.sample_rate * self.tx_inactive_duration)
                audio_to_save = self.tx_buffer[:-inactive_samples] if len(self.tx_buffer) > inactive_samples else self.tx_buffer
                if len(audio_to_save) > 0:
                    audio_path = self.get_audio_path() if self.get_audio_path else "/tmp/joi_audio.wav"
                    sf.write(audio_path, audio_to_save, self.sample_rate)
                    if self.on_audio_saved:
                        threading.Thread(target=self.on_audio_saved, args=(audio_path,)).start()
                self.code = 0
                self.tx_buffer = np.array([], dtype=np.float32)
                if self.on_code_change:
                    threading.Thread(target=self.on_code_change, args=(old_code, self.code)).start()

    def start(self):
        if self.running:
            return
        self.running = True
        self.current_time = 0.0
        self.last_loud_time = 0.0
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            blocksize=self.chunk_size,
            callback=self._audio_callback
        )
        self.stream.start()

    def stop(self):
        self.running = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def get_code(self):
        return self.code

    def clear_buffer(self):
        with self.lock:
            self.tx_buffer = np.array([], dtype=np.float32)
