# Active learning in Blauwdruk

The design space for human-in-the-loop learning on top of the trace
format and the live protocol. The first slice is implemented (`al.py`,
`Session.ask`); the rest is the roadmap, ordered by leverage.

## Why the player is the right surface

Active learning stands or falls on the cost of a query. The player makes
queries cheap and legible at once: the human sees the world state, the
agent's trail, its running thoughts, and then a concrete question with
enumerable options. Compare that with a terminal prompt asking about
"state (2,-1)". The same channel that renders the episode renders the
question, and the answered query is recorded into the trace, so every
human intervention is auditable afterwards: what was asked, what was on
the board, what the human said, what the agent did with it.

## Query taxonomy

1. **Norm elicitation (membership queries).** "May I cross this marked
   zone in this context?" The options are labels over a state or a
   state-action pair. This is the flagship type for normative MAS work:
   the red grammar marks exactly the places where the rulebook, not
   physics, decides. Implemented: `Session.ask` + `OracleMemory`.

2. **Preference queries.** Show two candidate trajectories (ghost trails
   on the plate) and ask which is better. This is the RLHF primitive at
   grid scale, and the natural way to elicit trade-offs (speed against
   caution, compliance against outcome). Needs a player affordance for
   rendering two trails side by side; protocol-wise it is one query with
   two option ids bound to trail overlays.

3. **Demonstration requests.** The agent asks the human to *show* the
   answer. The sandbox is already a full editor with a path pen; a
   demonstration query switches the viewer into "draw the route" mode and
   returns the polyline as the answer. Highest implementation cost,
   highest information per query.

4. **Corrective feedback.** The human interrupts an ongoing episode
   ("that step was wrong") rather than answering a posed question. The
   live protocol carries this as an unsolicited client message; the
   learner treats it as a negative label on the last transition.

5. **Credit-assignment queries.** After a failure, the agent replays the
   episode and asks "where did it go wrong?" — the human clicks a turn in
   the timeline. Cheap to render (the scrubber exists), and gives dense
   feedback tabular methods cannot get on their own.

## When to ask: strategies

- **Uncertainty gate** (implemented): ask when the top-two action values
  are within `gap`, or when the state has fewer than `min_visits` visits.
  Right default for tabular learners; embarrassingly simple and still the
  strongest baseline in most AL comparisons.
- **Query-by-committee** (implemented as a signal): train an ensemble on
  different seeds; vote entropy over argmax actions flags states where
  the data genuinely underdetermines the policy.
- **Risk-triggered asking:** ask *before* any action that is irreversible
  or crosses a marked (red) tile, regardless of value estimates. Norm
  semantics give this a crisp trigger the generic RL literature lacks:
  red ground is precisely "consult the rulebook", and the rulebook may be
  a person.
- **Expected value of information:** upgrade the gate from "am I unsure"
  to "would the answer change my plan"; requires a cheap plan-under-both-
  answers rollout, entirely feasible on small grids.
- **Budgeting:** every strategy runs under an explicit query budget
  (`UncertaintyGate.budget`); spent questions are the metric that
  matters. Answers persist (`OracleMemory`) so budgets amortise across
  episodes and across runs.

## Interaction contract in the player

- A query turn pauses the stream by construction: the server simply does
  not emit further turns until the answer arrives, so the player needs no
  special blocking logic.
- Options render as buttons in the narration margin; the chosen answer is
  written into the turn and displayed as a chip from then on, in both
  live views and saved replays.
- Unanswered queries in an offline trace render as open questions: a
  trace can end on one deliberately, as an exhibit of where a policy's
  knowledge stops.

## Evaluation

Measure AL the way the budget is spent: queries-to-competence (episodes
to threshold return per question asked), violation rate against query
budget (for norm elicitation), and answer reuse rate (how often
`OracleMemory` recall replaces a fresh question). All three fall out of
saved traces, since queries and outcomes live in the same file.

## Roadmap order

1. Preference queries with dual ghost trails (protocol: done; player:
   trail overlay rendering).
2. Credit-assignment clicks on the existing scrubber.
3. Demonstration mode reusing the sandbox path pen.
4. Natural-language answers (free-text option) feeding LLM-mediated
   norm interpretation — connects this to the justification work.
