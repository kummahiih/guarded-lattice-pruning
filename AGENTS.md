# Guarded Lattice Pruning

## When asked to implement the next task

Use [the MVP queue](doc/tasks/README.md) as the source of progress across threads. A request to implement the next task authorizes one task and its unit tests. Planning, review and status requests do not start implementation.

1. Read the queue from the latest default branch, or from the shared working branch if the user names one. Check the current checkout and outstanding work for the first unchecked ID. Preserve unrelated changes. Base the task on a revision containing the previous completed tasks.
2. Select the **first unchecked** entry in order. Read its linked prompt, shared fixtures and the relevant existing tests. Report the ID and the behavior to be delivered. Do not start a later task to work around an unfinished prerequisite.
3. If this ID is already in a branch or pull request, inspect that work first. Resume the existing change when appropriate. If it is complete and waiting for integration, identify the pending change instead of duplicating it or silently advancing. Only one thread should work on the next task at a time.
4. Implement just that prompt. Add a focused regression test, run it and run the complete suite using the [queue instructions](doc/tasks/README.md#running-the-tests). Do not mark the task done if tests fail, are skipped in place of required checks, or cannot run.
5. On success check only its box in the same change as the code and tests. Add an indented line below it with the test module, command or suite name, and actual outcome. Confirm the queue has not advanced in another thread before recording completion. Report changes, test results, outstanding limitations and the next ID, then stop.

In the handoff, identify the commit or branch containing the updated queue. If progress is only local or awaiting merge, state that explicitly. A fresh thread sees it when the change reaches the branch it reads. Respect the repository's normal review process. Never force-push or merge unrelated work. If all seven tasks are checked, report the milestone and stop.

## Reference scope

Use the Python standard library and local, deterministic unit tests for this queue. Keep the implementation independent of third-party research code. No package installation, network-dependent tests, external data, model downloads, simulations, benchmark runs, CI changes or publishing are required. The [design documents](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/README.md) describe later work. They do not authorize those actions.

A test result is evidence about the tested implementation. Keep the Lean replay, numerical assumptions, calibration comparisons and measured inference performance separate.
