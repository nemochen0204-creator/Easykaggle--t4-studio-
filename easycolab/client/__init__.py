"""Unified EasyColab v2 HTTP/SSE client shared by Desktop UI and MCP Server."""

from .http_client import EasyColabClient, TaskCancelledClientError, TaskResult

__all__ = ["EasyColabClient", "TaskCancelledClientError", "TaskResult"]
