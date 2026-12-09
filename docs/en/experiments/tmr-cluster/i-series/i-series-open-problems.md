# i Series: Cross-Cutting Open Problems

Date: 2026-12-09. Status: prototype research; no universal performance claim.
This note summarizes the problems that remain after the i0/i1 experiments and
the Qwen auto-hint prototype. Detailed evidence remains in the linked result
and reproduction pages; this page is the short cross-experiment view.

## Established

- i1 protocol adaptation is correct: ready/early/partial/PENDING, MIX, and
  sync-start bypass; 96 CPU integration cases, 100k selector scenarios, 10
  final diagnostic cases, and two upstream non-sync regressions passed.
- The 8-byte hint ABI and selector preserve the existing payload/descriptor
  layout; Qwen hint-off matches native on all 37 compute hashes.
- Successor-span underestimation was a real defect: the original full-R bridge
  arm regressed by +3.29%; after expanding the successor waves, full R is about
  -0.08% vs i1 FIFO and tail-only about -0.97%.
- The compiler prototype (pass, PassContext model, codegen, bindings, tests)
  compiles, and full Qwen metadata lowering/codegen succeeds.

## Problems

1. **The complete dynamic graph is not statically provable.** Qwen has 10,604
   compute tasks: 10,561 MANUAL and 43 AUTO. Every compute task's inclusive
   downstream closure contains an AUTO node. There are 36 unresolved local
   producers, 9 loops, and 5 AUTO call sites; the proof closes at `closed=0`.
   A high MANUAL ratio does not mean a high complete-tail ratio.
2. **The cost signal is not identifiable.** Calibrated task spans include
   queueing, partial claiming, and dispatch: for example, `gate_proj` measures
   36.9-43.8 us per block but 50-156 us for the joint task span. Using the span
   as intrinsic service bakes the current load into the model. The 36
   provisional tensor signatures lack scalar/content guards; `seq_lens` shape
   `[16]` does not prove the content is 3500.
3. **Intervals do not separate.** On the observed Qwen graph, 266,629
   same-ring/mask pairs produced zero strict promotions for both tail-only and
   full intervals at q=20.48 us and q=0.64 us under the old symmetric rule.
   21.15% of tasks' block lower bound quantizes to zero. Actual pop coverage is
   unmeasured; offline pairs are not opportunities.
4. **The actuator's opportunity set is capped.** The selector sees at most the
   first eight popped entries, requires the same shape/ring/mask, one promotion
   per pop, and no preemption. More precise scoring cannot create opportunities.
5. **End-to-end benefit is unproven.** Hint-on board runs (checkpoint E) were
   not executed: there are no order changes, promotion/claim matches, or paired
   bootstrap results. The Qwen hint-off vs native difference (+0.54%) is one
   session and descriptive only. The microbenchmark shows small tail-only gains
   on pure C/V but MIX regressions; in the shortroot pilot i1 FIFO itself was
   +12.20% vs native on bridge.
6. **Runtime information is not a global tail source.** Consumers do not
   execute before their producer completes, so completion/progress cannot
   subtract tail. The runtime can only raise a lower bound when it discovers a
   new consumer edge while the producer is still queued; it cannot prove an
   upper bound.
7. **The compiler prototype's proof boundary is narrow.** It covers closed
   straight-line MANUAL graphs only. Branch lower bounds currently use max
   (unsafe); per-task completeness is collapsed into a global `closed` flag.
   TaskId arrays, loop carries, conditional branches, and AUTO closures are not
   proven.

## Next steps

1. Fix soundness: per-task downstream completeness, branch min/max, a 0xFFFF
   upper sentinel, intrinsic service calibration, and exact cost keys; emit a
   per-task coverage matrix instead of a binary `closed`.
2. Recompute the asymmetric opportunity census on the existing Qwen trace:
   candidate lower bound vs complete-prefix upper bound. This is the cheapest
   go/no-go and must not reuse the old symmetric 0/266,629 result.
3. For fixed-shape Qwen decode, evaluate profile-guided precision: actual DAG
   including AUTO edges, queue wait separated from service, a 40-layer
   recurrence, cross-validation, and trace-driven simulation.
4. Measure the runtime floor: new consumer edges discovered while the producer
   is queued. Do not change the selector until the window is measured.
5. Only then run paired microbenchmark and Qwen A/B runs; the primary
   comparison against native must exclude zero in its confidence interval.
6. i2 observation and i3 feedback remain out of scope for this round.

## What not to do

- Treat unknown as zero, or claim an exact makespan or exact tail.
- Use an observed span as intrinsic service, or subtract completion progress.
- Use offline pair counts as actual pop opportunities.
- Expand the hint to 16/24 bytes before coverage is proven.
- Present a partial prototype as an end-to-end gain.
