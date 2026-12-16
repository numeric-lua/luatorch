# Release checklist

A non-author can cut a release with these steps.

1. Ensure `main` is clean and `./scripts/test.sh` passes (including the PTY
   test) and `luarocks lint luatorch-<version>-1.rockspec` is clean.
2. Bump the version in `lua/torch/init.lua`, `tests/test_profiler.lua`,
   `docs/api.md`, `README.md` and `ROADMAP.md`.
3. Add the `CHANGELOG.md` section and write `RELEASE_NOTES.md`.
4. Rename the existing `luatorch-<old>-1.rockspec` to `luatorch-<version>-1.rockspec`
   and update `version` and `tag`. Only the current rockspec is kept in the
   repository; older rockspecs stay on their GitHub releases.
5. Re-run `./scripts/test.sh` and `luarocks lint`.
6. Commit, create an **annotated** tag on `main`, push `main` then the tag.
7. Wait for the `test` and `Release` workflows for the tag to finish green.
8. The `Release` workflow creates the GitHub release and attaches the rockspec.
   Edit the notes to include the rockspec sha256 if the generated notes do not.
9. Generate and upload the checksum asset:
   `./scripts/checksums.sh <version> --upload`.
10. Upload the rockspec: `luarocks upload luatorch-<version>-1.rockspec`.
11. Verify `luarocks search luatorch` shows the version and both release assets
    (rockspec and `SHA256SUMS`) are present.
12. Remove any generated `.src.rock` and confirm the worktree is clean.

If Actions is queued or unavailable, create the release manually with the
rockspec asset and still upload to LuaRocks; record the deviation in the
release notes.
