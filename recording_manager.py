"""
Recording Manager for LiveKit Agent Calls

This module handles recording of agent calls using LiveKit's egress service.
Recordings are saved to S3 in OGG format.
"""

import os
import logging
from livekit import api

logger = logging.getLogger("outbound-caller")


class RecordingManager:
    """Manages call recording using LiveKit egress service."""

    def __init__(self):
        self.s3_bucket = os.getenv("S3_BUCKET")
        self.s3_region = os.getenv("S3_REGION", "ap-south-1")
        self.s3_access_key = os.getenv("S3_ACCESS_KEY")
        self.s3_secret_key = os.getenv("S3_SECRET_KEY")
        self.recording_started = False
        self.egress_id = None

    def is_enabled(self) -> bool:
        """Check if recording is enabled (S3 bucket configured)."""
        return bool(self.s3_bucket and self.s3_access_key and self.s3_secret_key)

    async def start_recording(self, room_name: str) -> bool:
        """
        Start recording for a room using LiveKit egress service.
        
        Args:
            room_name: Name of the LiveKit room to record
            
        Returns:
            True if recording started successfully, False otherwise
        """
        if not self.is_enabled():
            logger.warning("⚠️ Recording disabled: S3_BUCKET or S3 credentials not configured")
            return False

        if self.recording_started:
            logger.warning(f"⚠️ Recording already started for room {room_name}")
            return True

        try:
            logger.info(f"🎙️ Starting recording for room: {room_name}")
            logger.info(f"   S3 Bucket: {self.s3_bucket}")
            logger.info(f"   S3 Region: {self.s3_region}")
            logger.info(f"   File path: aicaller/{room_name}.ogg")

            lkapi = api.LiveKitAPI()
            
            # Start room composite egress (audio-only recording)
            egress_response = await lkapi.egress.start_room_composite_egress(
                api.RoomCompositeEgressRequest(
                    room_name=room_name,
                    audio_only=True,  # Audio-only recording
                    file_outputs=[
                        api.EncodedFileOutput(
                            file_type=api.EncodedFileType.OGG,
                            filepath=f"aicaller/{room_name}.ogg",
                            s3=api.S3Upload(
                                bucket=self.s3_bucket,
                                region=self.s3_region,
                                access_key=self.s3_access_key,
                                secret=self.s3_secret_key,
                            ),
                        )
                    ],
                )
            )
            
            # Store egress ID for potential future use (stopping recording, etc.)
            self.egress_id = egress_response.egress_id if hasattr(egress_response, 'egress_id') else None
            
            await lkapi.aclose()
            
            self.recording_started = True
            logger.info(f"✅ Recording started successfully for room {room_name}")
            if self.egress_id:
                logger.info(f"   Egress ID: {self.egress_id}")
            
            return True

        except Exception as e:
            logger.error(f"❌ Failed to start recording for room {room_name}: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            # Don't fail the call if recording fails - just log and continue
            return False

    async def stop_recording(self, room_name: str) -> bool:
        """
        Stop recording for a room (if needed in future).
        
        Args:
            room_name: Name of the LiveKit room
            
        Returns:
            True if recording stopped successfully, False otherwise
        """
        if not self.recording_started:
            logger.debug(f"Recording not started for room {room_name}")
            return True

        if not self.egress_id:
            logger.warning(f"⚠️ No egress ID available to stop recording for room {room_name}")
            return False

        try:
            logger.info(f"🛑 Stopping recording for room: {room_name} (Egress ID: {self.egress_id})")
            
            lkapi = api.LiveKitAPI()
            await lkapi.egress.stop_egress(
                api.StopEgressRequest(egress_id=self.egress_id)
            )
            await lkapi.aclose()
            
            self.recording_started = False
            self.egress_id = None
            logger.info(f"✅ Recording stopped successfully for room {room_name}")
            return True

        except Exception as e:
            logger.error(f"❌ Failed to stop recording for room {room_name}: {e}")
            return False

    def get_recording_url(self, room_name: str) -> str:
        """
        Get the S3 URL for the recording.
        
        Args:
            room_name: Name of the LiveKit room
            
        Returns:
            S3 URL for the recording file
        """
        if not self.s3_bucket:
            return ""
        
        # Construct S3 URL
        # Format: https://{bucket}.s3.{region}.amazonaws.com/{filepath}
        s3_url = f"https://{self.s3_bucket}.s3.{self.s3_region}.amazonaws.com/aicaller/{room_name}.ogg"
        return s3_url

