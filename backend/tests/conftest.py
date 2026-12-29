"""Never run test fixtures against the operator's database or external services."""

import os
from tempfile import TemporaryDirectory

_workspace = TemporaryDirectory(prefix="rca-pytest-")
os.environ.update(
    APP_ENV="test",
    RCA_SNAPSHOT_DIR="",
    DATABASE_URL=f"sqlite:///{_workspace.name}/db.sqlite",
    RCA_API_KEY="",
    OPENAI_API_KEY="",
    GEMINI_API_KEY="",
    PINECONE_API_KEY="",
    RCA_ISSUE_TOKEN="",
    SLACK_WEBHOOK_URL="",
    TEAMS_WEBHOOK_URL="",
    DISCORD_WEBHOOK_URL="",
    SMTP_HOST="",
    JIRA_TOKEN="",
    GITHUB_APP_ID="",
    SENTRY_CLIENT_SECRET="",
)
