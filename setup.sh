#!/bin/bash
set -e

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  ML Feature Store — Day 1 Setup"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# ── 1. Python venv ─────────────────────────────────────
echo "→ Creating virtual environment..."
if [ -d ".venv" ]; then
  echo "  .venv already exists — skipping"
else
  python3 -m venv .venv
  echo "  ✓ Created .venv"
fi

# ── 2. Install dependencies ────────────────────────────
echo "→ Installing dependencies..."
source .venv/bin/activate
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
echo "  ✓ All packages installed"

# ── 3. Copy .env ───────────────────────────────────────
echo "→ Setting up .env..."
if [ -f ".env" ]; then
  echo "  .env already exists — skipping"
else
  cp .env.example .env
  echo "  ✓ Created .env from .env.example"
fi

# ── 4. Create data dir ────────────────────────────────
mkdir -p data/baselines data/models
echo "  ✓ Created data/ directories"

# ── 5. Check Docker ───────────────────────────────────
echo "→ Checking Docker..."
if command -v docker &> /dev/null; then
  echo "  ✓ Docker found: $(docker --version)"
else
  echo "  ✗ Docker not found — install from https://docker.com"
  exit 1
fi

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Setup complete ✓"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "  NEXT STEPS:"
echo ""
echo "  1. Start the stack:"
echo "     docker-compose up -d"
echo ""
echo "  2. Activate venv:"
echo "     source .venv/bin/activate"
echo ""
echo "  3. Run the simulator:"
echo "     python -m feature_store.simulator"
echo ""
echo "  4. Run the feature pipeline:"
echo "     python -m feature_store.pipeline"
echo ""
echo "  5. Verify sub-10ms serving:"
echo "     python -m tests.test_latency"
echo ""
