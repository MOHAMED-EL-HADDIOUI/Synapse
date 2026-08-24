# Story: <short name>

## User story
As a <role>, I want <capability>, so that <benefit>.

## Acceptance criteria (Gherkin)
```gherkin
Feature: <feature name>

  Scenario: <happy path>
    Given <starting state>
    When <action>
    Then <expected result>

  Scenario: <edge case 1>
    Given <starting state>
    When <action>
    Then <expected result>

  Scenario: <edge case 2 — error/invalid input>
    Given <starting state>
    When <action>
    Then <expected result>
```

## QA procedure (manual, human-at-the-UI checklist)
Written from the point of view of a person operating the system through its
real interface (UI, CLI, or API) — not by reading the code. Each step should
be concrete enough that someone unfamiliar with the implementation could
follow it and know whether it passed.

1. <setup step>
2. <action step> → expect <observable result>
3. <action step> → expect <observable result>
4. <negative/edge case> → expect <observable result>

## Explicitly out of scope
- <thing this story does NOT cover, to keep the coder from over-building>

## Notes for the coder
- <any constraint: which modules this may touch, performance requirement, etc.>
