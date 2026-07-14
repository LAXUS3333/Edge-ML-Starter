# Contributing

The most useful contribution is an entry in `ERRORS.md`.

## Adding an error

Open a PR with one entry. Include:

1. **The error message as printed.** Not your summary of it. People search this
   file with Ctrl-F using the exact string they are staring at.
2. **The cause**, if you worked it out. "Not sure why, but this fixed it" is an
   acceptable and honest answer. Say that rather than inventing a reason.
3. **The fix**, as a command or diff someone can run.
4. **Your environment** if it matters: Kaggle, Colab, Pi 5, lab machine, Python
   version.

Do not add an error you have not personally hit. A file full of plausible-looking
entries copied from Stack Overflow is worse than no file, because people will
trust it.

## Code changes

Keep it boring. The point of this repo is that it works on the first try for
someone who has been debugging since 11 p.m. If a change makes the code more
elegant and harder to read, it is not an improvement here.

- New behaviour goes in `configs/default.yaml`, not in a hardcoded constant.
- Do not remove the export verification checks.
- Do not add a dependency without pinning it and saying why in the requirements
  comments.
