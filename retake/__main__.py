"""Run from a checkout: python -m retake tools | call NAME [JSON|-] | mcp."""
import argparse
import asyncio
from contextlib import redirect_stdout, suppress
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from pydantic import ValidationError

from . import TOOLS, catalog
from .workflow import Problem, execute


def error(code, message):
    return {'ok': False, 'code': code, 'error': message}


def call(args):
    if args.name not in TOOLS:
        return error('unknown_tool', 'Choose a tool from the tools command.')
    try:
        data = json.load(sys.stdin) if args.payload == '-' else json.loads(args.payload)
        request = TOOLS[args.name].model_validate(data)
    except json.JSONDecodeError:
        return error('invalid_input', 'Provide one JSON object or pass - and pipe JSON on stdin.')
    except ValidationError as issue:
        problems = ['.'.join(map(str, e['loc'])) + ': ' + e['msg'] for e in issue.errors(include_input=False)]
        return error('invalid_input', '; '.join(problems))
    try:
        with redirect_stdout(sys.stderr):
            return {'ok': True, **execute(request, args.workspace, args.allow_paid)}
    except Problem as issue:
        return error(issue.code, str(issue))
    except BlockingIOError:
        return error('busy', 'Another process holds this project. Check status before retrying.')
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as issue:
        # Backend exceptions can contain CDN links, prompts or full local paths.
        return error('pipeline_error', f'{type(issue).__name__}: inspect the local project log and status before retrying.')


async def serve(workspace, allow_paid):
    from mcp import types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server

    server = Server('retake', instructions='Start with doctor and status. Never authorize charges on behalf of a user. Inspect a preview before rendering.')

    @server.list_tools()
    async def list_tools():
        return [types.Tool(**entry) for entry in catalog(allow_paid)]

    @server.call_tool(validate_input=False)
    async def call_tool(name, arguments):
        # The pipeline binds project state at import. One process per request also
        # prevents child logs from ever sharing the protocol's stdout stream.
        if name not in TOOLS:
            result = error('unknown_tool', 'Choose a tool returned by tools/list.')
        else:
            command = [sys.executable, '-m', 'retake', '--workspace', str(workspace)]
            if allow_paid:
                command.append('--allow-paid')
            proc = await asyncio.create_subprocess_exec(
                *command, 'call', name, '-', cwd=Path(__file__).resolve().parents[1],
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL, start_new_session=True)
            try:
                output, _ = await proc.communicate(json.dumps(arguments).encode())
            except asyncio.CancelledError:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
                await proc.wait()
                raise
            try:
                result = json.loads(output)
            except json.JSONDecodeError:
                result = error('worker_failed', 'Worker stopped. Check status and pending receipts before resuming.')
        return types.CallToolResult(isError=not result['ok'], structuredContent=result,
                                    content=[types.TextContent(type='text', text=json.dumps(result))])

    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def main():
    parser = argparse.ArgumentParser(prog='python -m retake', description=__doc__, allow_abbrev=False)
    parser.add_argument('--workspace', type=Path, default=os.environ.get('RETAKE_WORKSPACE'), help='Trusted local work directory')
    parser.add_argument('--allow-paid', action='store_true', help='Permit explicitly approved uploads and inference')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('tools', help='JSON schemas for every tool')
    action = commands.add_parser('call', help='Run one named tool and return JSON')
    action.add_argument('name')
    action.add_argument('payload', nargs='?', default='{}', help='JSON object or - to read stdin')
    commands.add_parser('mcp', help='Run a stdio MCP server')
    args = parser.parse_args()
    if args.workspace:
        args.workspace = args.workspace.expanduser().resolve()
    if args.command == 'mcp':
        if not args.workspace or not args.workspace.is_dir():
            parser.error('mcp requires an existing --workspace or RETAKE_WORKSPACE.')
        asyncio.run(serve(args.workspace, args.allow_paid))
        return 0
    result = {'ok': True, 'tools': list(catalog(args.allow_paid))} if args.command == 'tools' else call(args)
    print(json.dumps(result, allow_nan=False))
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
