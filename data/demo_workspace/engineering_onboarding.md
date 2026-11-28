# Engineering Onboarding & System Setup Guide

## Two-Week Onboarding Roadmap
Every new engineer completes a structured 10-business-day onboarding program with an assigned **Onboarding Buddy** from their squad.

### Week 1: Access & Environment
- **Day 1–2:** Laptop setup, Okta SSO activation, GitHub organization invite, and AWS/GCP read-only sandbox provisioning.
- **Day 3–5:** Local Docker environment setup, running the full test suite (`pytest`), and shadowing an on-call rotation.

### Week 2: First Production Contribution
- **Day 6–8:** Pick up a labeled `good-first-issue` ticket, implement the fix with unit tests, and open a Pull Request.
- **Day 9–10:** Address code review feedback and deploy the change to staging via the automated CI/CD pipeline.

## Code Review & Pull Request Standards
- **Required Approvals:** Every PR to `main` requires **at least 2 approvals** (including 1 from a designated CODEOWNER).
- **Automated Gates:** CI must pass `ruff` linting, `mypy --strict` type checking, and `pytest` with a minimum **60% code coverage** threshold.
- **PR Size Guideline:** Keep pull requests under **400 lines of diff** whenever possible for faster, higher-quality reviews.
