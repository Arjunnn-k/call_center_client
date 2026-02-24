import logging
from pathlib import Path
import wave
from dotenv import load_dotenv
from livekit.agents import (
    JobContext,
    JobProcess,
    WorkerOptions,
    cli,
    Agent,
    AgentSession,
    RunContext,
    function_tool,
)
from livekit.plugins import silero, deepgram, openai, cartesia
from livekit import rtc

load_dotenv(".env.local")

logger = logging.getLogger("playing-audio")
logger.setLevel(logging.INFO)

AUDIO_PATH = Path(__file__).parent / "audio.wav"


class AudioPlayerAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""
                You are a helpful assistant communicating through voice. Don't use any unpronouncable characters.
                If asked to play audio, use the `play_audio_file` function.
            """
        )

    @function_tool
    async def play_audio_file(self, context: RunContext):
        """Play a local audio file"""
        logger.info("Playing WAV file from disk")

        with wave.open(str(AUDIO_PATH), 'rb') as wav_file:
            num_channels = wav_file.getnchannels()
            sample_rate = wav_file.getframerate()
            frames = wav_file.readframes(wav_file.getnframes())
            total_frames = wav_file.getnframes()

        audio_frame = rtc.AudioFrame(
            data=frames,
            sample_rate=sample_rate,
            num_channels=num_channels,
            samples_per_channel=total_frames,
        )

        async def audio_generator():
            yield audio_frame

        await self.session.say("Playing audio file", audio=audio_generator())

        return None, "I've played the audio file for you."

    async def on_enter(self):
        self.session.generate_reply()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    await ctx.connect()

    ctx.log_context_fields = {"room": ctx.room.name}
    logger.info(f"Connected to room: {ctx.room.name}")

    # Use LiveKit plugins (same as your working nissan-agent.py)
    stt = deepgram.STT(
        model="nova-3",
        language="en",
        interim_results=True,
    )
    llm = openai.LLM(model="gpt-4o-mini")
    tts = cartesia.TTS(
        voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc",
    )

    session = AgentSession(
        stt=stt,
        llm=llm,
        tts=tts,
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    await session.start(agent=AudioPlayerAgent(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            agent_name="audio-player",
        )
    )
