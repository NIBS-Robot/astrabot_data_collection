'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-04-23 10:34:16
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-04-23 11:14:55
FilePath: /code/projects/robot_learning/robot_learning/dora_node/test/test_mic_usb_node.py
Description: 

'''
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
import queue
import threading
import time

def record_audio(output_file="output.wav", sample_rate=44100, channels=1):
    """
    Record audio from USB microphone with manual control.
    Press Enter to start recording, then press Enter again to stop.
    
    Args:
        output_file (str): Path to save the WAV file
        sample_rate (int): Sampling rate in Hz
        channels (int): Number of audio channels (1 for mono, 2 for stereo)
    """
    # Create a queue to store audio chunks
    audio_queue = queue.Queue()
    # Flag to control recording state
    recording = False
    # Flag to control the main loop
    running = True

    def audio_callback(indata, frames, time, status):
        if recording:
            audio_queue.put(indata.copy())

    def toggle_recording():
        nonlocal recording
        recording = not recording
        if recording:
            print("Recording started... Press Enter again to stop.")
        else:
            print("Recording stopped.")
            running = False

    # Start the recording stream
    with sd.InputStream(callback=audio_callback,
                       channels=channels,
                       samplerate=sample_rate,
                       dtype=np.float32):
        print("Press Enter to start recording...")
        input()  # Wait for first Enter press
        toggle_recording()
        
        # Wait for second Enter press
        input()
        toggle_recording()

    # Combine all audio chunks
    audio_chunks = []
    while not audio_queue.empty():
        audio_chunks.append(audio_queue.get())

    if len(audio_chunks) > 0:
        # Combine all chunks
        recording_data = np.concatenate(audio_chunks)
        
        # Convert to 16-bit PCM
        recording_data = np.int16(recording_data * 32767)
        
        # Save as WAV file
        write(output_file, sample_rate, recording_data)
        print(f"Recording saved to {output_file}")
        return recording_data
    else:
        print("No audio was recorded.")
        return None

if __name__ == "__main__":
    try:
        audio_data = record_audio()
    except Exception as e:
        print(f"Error during recording: {e}")