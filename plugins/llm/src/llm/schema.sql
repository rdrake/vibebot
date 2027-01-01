-- Tables of LLM.db. Run on every start, so each statement must be safe to
-- repeat. How to change a table: LLMDatabase._create_schema in persistence.py.

CREATE TABLE IF NOT EXISTS reminders (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    event_name         TEXT UNIQUE NOT NULL,
    nick               TEXT NOT NULL,
    channel            TEXT NOT NULL,
    message            TEXT NOT NULL,
    fire_at            REAL NOT NULL,
    created_at         REAL NOT NULL,
    action_prompt      TEXT NOT NULL DEFAULT '',
    account            TEXT,
    chain_position     INTEGER NOT NULL DEFAULT 1,
    recurrence_seconds INTEGER,
    recurrence_rrule   TEXT,
    watch_mode         INTEGER NOT NULL DEFAULT 0,
    -- The message that set the reminder, so that its reply can be threaded.
    reply_msgid        TEXT NOT NULL DEFAULT '',
    -- Where to say it. '' in reminders set before this was stored.
    network            TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_reminders_fire_at ON reminders(fire_at);

CREATE TABLE IF NOT EXISTS scheduled_llm_tasks (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    event_name         TEXT UNIQUE NOT NULL,
    creator_nick       TEXT NOT NULL,
    account            TEXT,
    channel            TEXT NOT NULL,
    network            TEXT NOT NULL,
    -- The raw IRC line. Pickling an IrcMsg loses its tags.
    wire_msg           TEXT NOT NULL,
    prompt             TEXT NOT NULL,
    fire_at            REAL NOT NULL,
    created_at         REAL NOT NULL,
    recurrence_seconds INTEGER,
    recurrence_rrule   TEXT,
    chain_position     INTEGER NOT NULL DEFAULT 1,
    watch_mode         INTEGER NOT NULL DEFAULT 0,
    -- A nick or channel to answer in. NULL is the channel it was set in.
    reply_target       TEXT
);
CREATE INDEX IF NOT EXISTS idx_scheduled_llm_tasks_fire_at
    ON scheduled_llm_tasks(fire_at);
CREATE INDEX IF NOT EXISTS idx_scheduled_llm_tasks_account
    ON scheduled_llm_tasks(account);
CREATE INDEX IF NOT EXISTS idx_scheduled_llm_tasks_creator_nick
    ON scheduled_llm_tasks(creator_nick);
CREATE INDEX IF NOT EXISTS idx_scheduled_llm_tasks_owner_channel
    ON scheduled_llm_tasks(account, creator_nick, channel);

CREATE TABLE IF NOT EXISTS usage (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp         REAL NOT NULL,
    nick              TEXT NOT NULL,
    channel           TEXT NOT NULL,
    command           TEXT NOT NULL,
    model             TEXT NOT NULL,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost              REAL NOT NULL DEFAULT 0.0,
    prompt            TEXT NOT NULL DEFAULT '',
    status            TEXT NOT NULL DEFAULT 'success',
    error_detail      TEXT NOT NULL DEFAULT '',
    -- Nothing writes it; every insert stores ''.
    rendered_prompt   TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_usage_timestamp ON usage(timestamp);
CREATE INDEX IF NOT EXISTS idx_usage_nick      ON usage(nick);
CREATE INDEX IF NOT EXISTS idx_usage_channel   ON usage(channel);

CREATE TABLE IF NOT EXISTS conversations (
    nick          TEXT NOT NULL,
    channel       TEXT NOT NULL,
    messages      TEXT NOT NULL,
    last_activity REAL NOT NULL,
    PRIMARY KEY (nick, channel)
);

CREATE TABLE IF NOT EXISTS memories (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    nick           TEXT NOT NULL,
    fact           TEXT NOT NULL,
    source_channel TEXT NOT NULL,
    created_at     REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memories_nick ON memories(nick);

-- A fact waits here until it is mentioned often enough to become a memory.
CREATE TABLE IF NOT EXISTS memory_candidates (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    nick           TEXT NOT NULL,
    fact           TEXT NOT NULL,
    mentions       INTEGER NOT NULL DEFAULT 1,
    first_seen     REAL NOT NULL,
    last_seen      REAL NOT NULL,
    source_channel TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_candidates_nick ON memory_candidates(nick);

CREATE TABLE IF NOT EXISTS memory_cleanup_state (
    nick                TEXT PRIMARY KEY,
    saves_since_cleanup INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS user_instructions (
    nick        TEXT PRIMARY KEY,
    instruction TEXT NOT NULL,
    updated_at  REAL NOT NULL
);

-- Apart from user_instructions, so that @instruct stays out of the verse.
CREATE TABLE IF NOT EXISTS user_avatar_personas (
    nick       TEXT PRIMARY KEY,
    persona    TEXT NOT NULL,
    updated_at REAL NOT NULL
);

-- Keyed by account when identified, by nick otherwise.
CREATE TABLE IF NOT EXISTS user_timezones (
    nick       TEXT PRIMARY KEY,
    tz         TEXT NOT NULL,
    updated_at REAL NOT NULL
);

-- Answers to CTCP TIME. A NULL offset is a client that never answered.
CREATE TABLE IF NOT EXISTS user_clock_offsets (
    nick           TEXT PRIMARY KEY,
    offset_seconds INTEGER,
    probed_at      REAL NOT NULL
);

-- Each speaker's latest message per channel, for the react tool.
CREATE TABLE IF NOT EXISTS last_msgids (
    network TEXT NOT NULL,
    channel TEXT NOT NULL,
    nick    TEXT NOT NULL,
    msgid   TEXT NOT NULL,
    seen_at REAL NOT NULL,
    PRIMARY KEY (network, channel, nick)
);

-- Who asked to hear when a nick signs on, and where to say it. The server
-- forgets a MONITOR list on disconnect, so it is sent again from here.
CREATE TABLE IF NOT EXISTS nick_watches (
    network    TEXT NOT NULL,
    nick       TEXT NOT NULL,
    requester  TEXT NOT NULL,
    target     TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (network, nick, requester)
);

-- Who asked to hear when a flight lands. The last sighting is kept, because a
-- plane out of receiver range is absent from the feed. ``outbox`` is a line not
-- said yet: the plane may be gone from the feed before the bot is back online.
CREATE TABLE IF NOT EXISTS flight_watches (
    id          INTEGER PRIMARY KEY,
    network     TEXT NOT NULL,
    target      TEXT NOT NULL,
    nick        TEXT NOT NULL,
    account     TEXT,
    ident       TEXT NOT NULL,
    created_at  REAL NOT NULL,
    checked_at  REAL NOT NULL DEFAULT 0,
    flying      INTEGER NOT NULL DEFAULT 0,
    seen_at     REAL,
    lat         REAL,
    lon         REAL,
    altitude_ft INTEGER,
    descending  INTEGER NOT NULL DEFAULT 0,
    outbox      TEXT NOT NULL DEFAULT '',
    ended       INTEGER NOT NULL DEFAULT 0
);

-- One row: the commit the owner was last told the bot runs, so that the notice
-- after a deploy can list what changed since.
CREATE TABLE IF NOT EXISTS announced_commit (
    id  INTEGER PRIMARY KEY CHECK (id = 1),
    sha TEXT NOT NULL
);

-- The retry queue that ADR 0012 removed.
DROP TABLE IF EXISTS pending_tasks;
