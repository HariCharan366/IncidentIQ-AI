# Project Instructions: Default Git Workflow

Whenever changes are completed on project files in this repository, automatically save and push all changes to GitHub using this workflow:

1. **Check files**: Inspect all modified and newly created files (`git status`), verify `.env` and local environment artifacts (`.venv/`, `__pycache__/`, `.pytest_cache/`) remain ignored, and ensure no API keys, passwords, or secrets appear in changed files.
2. **Run tests**: Execute the relevant tests (such as `.\.venv\Scripts\python.exe -m pytest -v`) and confirm all tests pass. Never push broken code or failing tests.
3. **Stage changes**: Run `git add .` (and confirm `.env` is not staged).
4. **Commit**: Create a commit with a clear, meaningful commit message describing the completed change.
5. **Push**: Push the commit to the currently configured GitHub remote and branch (`origin` / current branch, e.g., `git push origin main`).

## Safety Rules
- Push every completed change automatically; do not ask the user to manually push.
- Never overwrite or delete existing Git history, and never force-push.
- Never modify, stage, print, or expose `.env`, API keys, passwords, or other secrets.
- If a push fails, diagnose and explain the error and how to fix it without deleting files or overwriting remote work.
