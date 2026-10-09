"""DUJI unattended Production auth V1. Ops only. Does not change research engines."""

MODULE_ID = "DUJI_UNATTENDED_PRODUCTION_AUTH_V1"
PINNED_CLI = "vercel@59.17.0"
VERCEL_PROJECT = "duji"
VERCEL_PROJECT_ID = "prj_LekiBAx7hg9d49ziIjtBIKzYa9dN"
VERCEL_ORG_ID = "team_VwdAyBY17U05JWM9j2MwSPj5"
LIVE_PRODUCTION_URL = "https://www.dujee.co.uk"
KNOWN_GOOD_RELEASE_SHA = "d7ad87ceedfa21f5207047288c5955877700b6cc"
KNOWN_GOOD_SESSION = "2026-09-24"

KEYCHAIN_SERVICE = "duji-vercel-token"
TOKEN_FILE_REL = ".config/duji/vercel_token"
CLI_AUTH_REL = "Library/Application Support/com.vercel.cli/auth.json"
OFFICIAL_DEPLOY_REL = "scripts/duji_production_deploy.sh"

# Daily V1 research pipeline stays approval-stopped. This ops layer replaces
# the human Production approval after all scientific gates have already passed.
DAILY_RELEASE_HUMAN_APPROVAL_REQUIRED = False
INTERACTIVE_VERCEL_LOGIN_REQUIRED = False
AUTOMATIC_PRODUCTION_DEPLOY_ENABLED = True
AUTO_RETRY = False

MARKET_COMPLETENESS_GATE = True
RELEASE_SHA_GATE = True
CLEAN_ROOT_GATE = True
AUTH_PREFLIGHT_GATE = True
ANTI_ROLLBACK_GATE = True
B1_GATE = True
POST_DEPLOY_SHA_GATE = True
LIVE_SMOKE_GATE = True

DURABLE_SOURCES = frozenset({"ENV", "FILE", "KEYCHAIN"})
CLI_SOURCE = "CLI_AUTH_JSON"

ONE_TIME_HUMAN_ACTION = (
    "Create one Vercel token for team team_VwdAyBY17U05JWM9j2MwSPj5 / project duji "
    "at https://vercel.com/account/settings/tokens then store it locally (never chat, never git): "
    "security add-generic-password -a \"$USER\" -s duji-vercel-token -w "
    "OR umask 077 && mkdir -p \"$HOME/.config/duji\" && edit \"$HOME/.config/duji/vercel_token\" "
    "then chmod 600. Then rerun: python -m app.research.duji_unattended_production_auth_v1 --preflight"
)

SECRET_KEYS = (
    "TUSHARE_TOKEN",
    "VERCEL_TOKEN",
    "DATABASE_PASSWORD",
    "DATABASE_URL",
    "SUPABASE",
    "PASSWORD",
    "SECRET",
    "TOKEN",
    "CREDENTIAL",
    "REFRESH",
)
