---
name: git-pr-workflow
description: Apply this repository's Git branching, Pull Request, merge/rebase, release, and hotfix conventions. Use when creating branches, preparing or reviewing PRs, updating a branch from develop/main, choosing a GitHub PR merge method, releasing develop to main, or handling an urgent hotfix.
---

# Git and Pull Request Workflow

## Goal

Keep `main` stable, use `develop` as the integration branch, and make all changes
through reviewable short-lived branches.

## Inspect first

Before changing Git state:

```bash
git status --short --branch
git remote -v
git branch --show-current
```

If the task depends on the latest remote state:

```bash
git fetch --prune
```

Do not discard existing user changes.

## Choose the branch type

### Feature

Start from `develop`:

```bash
git switch develop
git pull --ff-only origin develop
git switch -c feat/<short-name>
```

Target PR: `develop`.

Default PR merge: **Squash and merge**.

### Normal bug fix

Start from `develop`:

```bash
git switch develop
git pull --ff-only origin develop
git switch -c fix/<short-name>
```

Target PR: `develop`.

Default PR merge: **Squash and merge**.

### Urgent production hotfix

Start from `main`:

```bash
git switch main
git pull --ff-only origin main
git switch -c hotfix/<short-name>
```

Target PR: `main`.

Default PR merge: **Squash and merge**.

After it is merged, sync `main` back to `develop`, preferably via a
`main -> develop` PR using **Create a merge commit**.

## Protected main policy

For any change targeting `main`:

- never push directly to `main`;
- create a Pull Request;
- require at least 1 reviewer approval;
- respect repository checks/rules;
- do not bypass protection;
- do not merge without an explicit user request.

## Updating a working branch

### Rebase a private short-lived branch

Use when the branch is owned by one developer/agent and clean linear history is
desired:

```bash
git fetch origin
git rebase origin/develop
```

For a hotfix branch, rebase against `origin/main` instead.

If the rebased branch already exists on the remote:

```bash
git push --force-with-lease
```

Never use plain `--force`.

### Merge the target branch into the working branch

Use when the branch is shared, when rewriting commits is undesirable, or when team
policy prefers explicit merge history:

```bash
git fetch origin
git merge origin/develop
```

Do not rebase shared `main` or `develop`.

## Choosing the GitHub PR merge method

### Squash and merge

Use when a PR represents one logical change and its internal commits include WIP,
review fixes, lint fixes, or other noise.

Default for:

- `feat/* -> develop`
- `fix/* -> develop`
- `hotfix/* -> main`

Benefits:

- one logical PR becomes one commit;
- concise branch history;
- easy revert by PR-sized change.

### Create a merge commit

Use when preserving the integration boundary matters.

Default for:

- `develop -> main`
- `main -> develop` after hotfix

Use it when the branch/release boundary should remain visible in history or when
the branch contains meaningful commits that should remain grouped.

### Rebase and merge

Use only when:

- the PR commits are already clean and meaningful;
- the team wants a linear target history;
- preserving each commit is useful;
- no explicit merge commit is desired.

Do not choose it merely to avoid thinking about noisy commits; use squash instead
for noisy/WIP histories.

## Preparing a PR

Before proposing or creating a PR:

1. Check `git status`.
2. Review the diff.
3. Run relevant tests/lint/type checks.
4. Confirm the branch target is correct.
5. Confirm no unrelated changes are included.
6. Link the Issue when one exists.
7. Summarize:
   - what changed;
   - why;
   - how it was tested;
   - known risks or follow-ups.

When the PR should close an Issue, use:

```text
Closes #<issue-number>
```

or:

```text
Fixes #<issue-number>
```

## Safety

Do not push, create a PR, merge, delete a remote branch, or force-push unless the
user explicitly requested that remote action.

Never claim a remote operation succeeded unless its command/tool result confirms it.
