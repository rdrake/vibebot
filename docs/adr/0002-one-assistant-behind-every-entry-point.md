# 0002: One assistant behind every entry point

Decided 2026-04-11.

## Context

Asking, managing reminders and drawing each had their own path to the model, with their own routing and policy. People mix them freely: "remind me in two hours" and "draw a sunset" arrive as ordinary chat.

## Decision

One backend, `assistant_completion`, runs a loop in which the model calls tools. Commands, private messages and lines that name the bot are all ways into it. A route profile (`profile.py`) sets which tools, prompt and output limit each entry point gets.

The server, not the prompt, decides who may do what. The model never chooses the channel, nick, account or capability a tool acts for.

## Consequences

- A new ability is a tool, and works from chat without a new command.
- Commands stay for people who prefer them.
- Access checks live in code, where a prompt injection can't reach them.
