import logging
import os
import time
from typing import Optional
import requests
from pathlib import Path

logger = logging.getLogger(__name__)


class AssemblyAITranscriber:
    """Handles audio transcription using AssemblyAI API."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("ASSEMBLYAI_API_KEY")
        if not self.api_key:
            raise ValueError("ASSEMBLYAI_API_KEY environment variable not set")

        self.base_url = "https://api.assemblyai.com/v2"
        self.headers = {
            "Authorization": self.api_key,
            "Content-Type": "application/json",
        }

    def transcribe_file(self, audio_file_path: str, max_retries: int = 30) -> str:
        """Transcribe an audio file using AssemblyAI."""
        try:
            upload_url = self._upload_audio(audio_file_path)
            transcript_id = self._submit_transcription(upload_url)
            transcript_text = self._poll_transcription(transcript_id, max_retries)
            return transcript_text
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise

    def _upload_audio(self, audio_file_path: str) -> str:
        """Upload audio file to AssemblyAI and return the URL."""
        url = f"{self.base_url}/upload"

        try:
            with open(audio_file_path, "rb") as f:
                response = requests.post(
                    url,
                    headers={"Authorization": self.api_key},
                    data=f,
                    timeout=60,
                )
            response.raise_for_status()
            return response.json()["upload_url"]
        except Exception as e:
            logger.error(f"Audio upload failed: {e}")
            raise

    def _submit_transcription(self, audio_url: str) -> str:
        """Submit audio for transcription and return transcript ID."""
        url = f"{self.base_url}/transcript"

        payload = {
            "audio_url": audio_url,
            "language_code": "en",
        }

        try:
            response = requests.post(
                url, json=payload, headers=self.headers, timeout=30
            )
            response.raise_for_status()
            return response.json()["id"]
        except Exception as e:
            logger.error(f"Transcription submission failed: {e}")
            raise

    def _poll_transcription(
        self, transcript_id: str, max_retries: int = 30
    ) -> str:
        """Poll for transcription completion."""
        url = f"{self.base_url}/transcript/{transcript_id}"

        for attempt in range(max_retries):
            try:
                response = requests.get(url, headers=self.headers, timeout=30)
                response.raise_for_status()
                result = response.json()

                if result["status"] == "completed":
                    return result.get("text", "")
                elif result["status"] == "error":
                    raise ValueError(f"Transcription error: {result.get('error')}")

                time.sleep(2)

            except Exception as e:
                logger.error(f"Polling failed on attempt {attempt + 1}: {e}")
                if attempt == max_retries - 1:
                    raise

        raise TimeoutError("Transcription polling timed out")
