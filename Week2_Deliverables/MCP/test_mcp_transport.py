
import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    server_path = Path(__file__).with_name("tunisovereign_mcp.py")

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_path)],
        env=None,
    )

    print("=== MCP TRANSPORT TEST ===")

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            print("Connection: SUCCESS")

            tools = await session.list_tools()
            print("\nRegistered tools:")
            for tool in tools.tools:
                print("-", tool.name)

            resources = await session.list_resources()
            print("\nRegistered resources:")
            for resource in resources.resources:
                print("-", resource.uri)

            prompts = await session.list_prompts()
            print("\nRegistered prompts:")
            for prompt in prompts.prompts:
                print("-", prompt.name)

            result = await session.call_tool(
                "evaluate_cold_chain",
                {
                    "temperature_c": 9.5,
                    "min_temperature_c": 2.0,
                    "max_temperature_c": 8.0,
                },
            )

            print("\nCold-chain tool result:")
            print(result)


if __name__ == "__main__":
    asyncio.run(main())
