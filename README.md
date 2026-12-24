# reemote-testing

Fixture framework for [reemote](https://github.com/kimjarvis/reemote): generate
Python unit tests from JSON and YAML fixture files.

The package provides `reemote_testing.facts.make_fact_tests` and
`reemote_testing.operations.make_operation_tests`. Each factory reads fixture
cases from a directory and returns a `unittest.TestCase` subclass with one test
method per fixture file. Fact tests script `Host._run_shell` responses and drive
the real async `Fact.process`; operation tests inject fixture facts through a
`FactCache` subclass, drain the operation's async generator, and compare the
normalized command descriptors plus `ctx.changed` / `ctx.reason`.

Ported from `pyinfra-testing` (MIT, Copyright (C) 2025 Nick Barrett); see
`LICENSE.md`.
