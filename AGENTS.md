# AGENTS.md

## Testing

Lazy about test count, never about risk. A test must catch a bug someone would actually ship.

**Add one small test when the change has:**
- A branch, loop, or parser
- Money, time, auth, or security logic
- A bug fix (one regression test that fails before the fix)

**Skip tests for:**
- Refactors, renames, formatting, config, or glue code with no logic
- Removed code. Don't write tests asserting something was deleted or no longer exists
- Constants, enums, or static values
- Trivial code, framework behavior, or "was it called" checks
- Anything existing tests already cover. Update those instead of adding new ones

**Rules:**
- Test behavior, not implementation
- Mock only external boundaries (network, DB, time, filesystem)
- Never delete or weaken existing tests to make CI pass