import asyncio
import os
from dotenv import load_dotenv

from livekit import agents
from livekit.agents import AgentSession, Agent
from livekit.plugins import cartesia, deepgram, silero, openai
from livekit.plugins.turn_detector.multilingual import MultilingualModel


load_dotenv()


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="You are a helpful voice AI assistant.")



async def entrypoint(ctx: agents.JobContext):
    llm_model = openai.LLM(
        model="deepseek/deepseek-chat-v3-0324",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1"
    )
    stt_model = deepgram.STT(
        model="nova-3",
        api_key=os.getenv("DEEPGRAM_API_KEY")
    )
    tts_model = cartesia.TTS(
        model="sonic-2",
        voice="f786b574-daa5-4673-aa0c-cbe3e8534c02",
        api_key=os.getenv("CARTESIA_API_KEY")
    )

    session = AgentSession(
        stt=stt_model,
        llm=llm_model,
        tts=tts_model,
        vad=silero.VAD.load(),
        turn_detection=MultilingualModel(),
    )

    assistant = Assistant()

    await session.start(
        room=ctx.room,
        agent=assistant,
    )

    await session.generate_reply(
        instructions="Greet the user and offer your assistance."
    )


if __name__ == "__main__":
    agents.cli.run_app(
        agents.WorkerOptions(entrypoint_fnc=entrypoint)
    )
