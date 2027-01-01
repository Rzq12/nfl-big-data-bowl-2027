# One Rep Is a Rumor

**How much of a receiver's Combine workout can you trust, and for how long?**

*Track: [OPEN or UNIVERSITY, choose before submitting]*

## The short version

A wide receiver runs about 13 on-field drills in Indianapolis. The tracking chip turns every one of them into numbers, and every number looks like a grade. We asked which of those grades a team should carry into the season, and when to throw them away.

- **One drill is close to noise.** Two drills run by the same receiver in the same workout barely agree about him (correlation 0.03 to 0.14).
- **The whole workout is usable.** Averaged over 13 drills, readings of speed, burst and bend reach a reliability of 0.56 to 0.64. Braking does not (0.26).
- **His own NFL routes replace most of it by the second game.** That holds for speed, burst and braking.
- **Bend may be worth keeping longer.** After 100 NFL routes, the Combine still ranked receivers on later bend as well as those 100 routes did. This is a lead, not a proven result, and we show how far it holds.

**Table 1. The receiver card**

| Trait | One drill, reliability | Whole workout, reliability | Gap needed, one drill | Gap needed, whole workout | When NFL routes take over |
|---|---|---|---|---|---|
| Speed | 0.10 | 0.59 | 3.5 SD | 1.0 SD | 20 routes, about game 2 |
| Burst | 0.14 | 0.64 | 3.0 SD | 0.9 SD | 5 routes, game 1 |
| Brake | 0.03 | 0.26 | 6.4 SD | 2.0 SD | 20 routes, about game 2 |
| Bend | 0.11 | 0.56 | 3.4 SD | 1.0 SD | Not within 100 routes |

*Gap needed: how far apart two receivers must be before the higher one is truly better about 80% of the time. NFL routes take over when they beat the workout in at least 90% of resamples.*

## What a team does with it

**Before the draft.** Do not write "elite bend on the dagger" in a report. Average the workout first. Then treat two receivers less than one standard deviation apart as tied. With a single drill the required gap is about three standard deviations or more, and few pairs of receivers are that far apart.

**Weeks 1 and 2.** Use the workout as a weak starting estimate for a rookie who has not played. Leave burst out, because it showed no carryover.

**Once he has 20 routes, about week 3.** For speed, burst and braking, grade the receiver on his own routes and drop the workout.

**Through midseason.** For bend, average the workout and his NFL routes half and half. That simple blend beat NFL routes alone at every checkpoint from 5 to 100 routes.

## Measuring a route the same way twice

We read Combine drills and NFL routes with one function. Player positions are smoothed over 0.3 seconds, and acceleration is split into the part along his path and the part across it.

- **Speed:** top speed.
- **Burst:** how hard he gains speed.
- **Brake:** how hard he loses it.
- **Bend:** how hard he turns while moving, measured as sideways acceleration.

Each Combine rep is scored against the same drill in the same draft class. Each NFL route is scored against the same route type in the same season, so nobody earns bend by being sent on more in-breaking routes. We use regular-season routes only, from the snap until the ball arrives, the play ends or 4.5 seconds pass. That leaves 103 receivers with a workout score, 33,200 NFL routes, and 59 receivers with both a workout score and at least 100 routes.

## One drill is a rumor

Michael Wilson ran 13 drills. Among receivers who ran that many, he has the most NFL routes, which is why we picked him. His top speed ranked anywhere from the 1st percentile to the 100th depending on the drill. His bend ran from the 10th to the 100th.

![Figure 1](figures/fig1_one_receiver.png)

*Figure 1. One receiver's route drills (left) and his rank in each drill and overall (right).*

He is not unusual. If a drill described the player, two drills would agree about him. They do not. Reliability climbs only as drills are added, and it takes 8 to 11 of them before a reading is half signal. Body size does not explain this: removing height and weight leaves the workout figures almost unchanged.

![Figure 2](figures/fig2_reliability.png)

*Figure 2. Agreement between two separate sets of drills, by number of drills in each set.*

Braking never gets there. At this rate it would take 37 drills. A team that cares about braking needs a drill built to measure it, run more than once.

## Why we stopped looking for the magic drill

We started by looking for one drill that predicts NFL movement, and we found one. Bend on the dagger route tracked bend on NFL routes at 0.34, the best of 52 drill and trait pairs. In the 2023 class it was 0.42. In the 2025 class it was −0.09.

So we tested the search itself. Split the receivers in half at random, pick the best drill in one half, then check it in the other half. Over 400 tries, the winning drill typically scored 0.49 where it was found and 0.05 where it was checked (medians).

![Figure 3](figures/fig3_best_drill.png)

*Figure 3. The best drill in one half of the receivers, and the same drill in the other half.*

Any club, or any Big Data Bowl entry, that reports its best single drill from a class this size should expect a similar drop.

## What reaches Sunday

Pooling removes the need to pick. That leaves four tests, one per trait, each controlling for weight, draft slot and draft class.

![Figure 4](figures/fig4_transfer.png)

*Figure 4. Link between the whole workout and the same trait on NFL routes.*

The links are faint. Braking is the largest at 0.28, but none of the four survives a correction for testing four traits (smallest corrected p = 0.12). The weak side is not the NFL side, where the same traits have a reliability of 0.78 to 0.93. With 59 receivers we could only reliably detect a link of about 0.37, so small effects may be hiding here.

None of the four workout scores showed a clear link to separation or to yards per route either.

## When the workout goes out of date

A rookie's first NFL routes compete with his Combine. We took the 46 receivers with at least 200 routes and tried to predict how they moved after route 100, using either the workout or their first 5, 10, 20 and up to 100 routes.

![Figure 5](figures/fig5_expiry.png)

*Figure 5. What predicts later movement: the workout, the first NFL routes, or an even blend.*

For speed, the first 20 routes reach 0.63 against 0.26 for the workout. Workout burst showed no value (−0.10). Braking flips by route 20.

Bend behaves differently. The workout reaches 0.38, and 100 NFL routes reach 0.39. An even blend reaches 0.49.

**How much should you believe the bend result?** We did not predict it, so we tried to break it.

- It is positive in all three draft classes (0.42, 0.32 and 0.57).
- It is positive at all five cut-offs we tried (0.25 to 0.41).
- It survives removing the dagger drill (0.34).
- With weight, draft slot, class and the receiver's own early routes removed, 0.31 remains. Corrected for four traits, that has p = 0.15.
- Among the 34 receivers with 300 or more routes, the same figure falls to 0.09.

The direction is steady and the evidence is thin. The 2026 class is the right test.

Our best explanation is that bend on NFL routes moves with a receiver's role, so early routes describe his job as much as his body. We have not tested that.

## Limits

- Combine drills are run on air. Nothing here measures how a receiver handles contact or coverage.
- Receivers with 100 or 200 NFL routes are the ones who earned playing time. The results describe them, not the whole draft class.
- The release holds only usable tracked attempts, usually one per drill. More repeats would raise every reliability figure.
- This work was exploratory. We also tried route disguise, fatigue and fast starts against man coverage. None held up, and the notebook lists what happened to each.

## Recommendation for the Combine

Keep the on-field workout and change how it is reported. Publish the pooled reading with its margin, not 13 separate numbers. If time allows one change, we would repeat the drills that ask for a hard stop, because braking is the trait the current workout cannot grade.

## Related work, data and code

Other public entries reached parts of this first. "Grade the Workout, Not the Rep" by wonholee97 pools drills across several positions. "GRIP" by kaushikkaushik argues for tiers and minimum gaps. Our rule for dropping shortened clips comes from "The Combine Can't See the Cut" by candiceevawilliams. What we add is the receiver-only card, the test of the drill search, and the point at which NFL routes replace each reading.

Every number comes from the attached notebook, which uses only the competition data (NFL and Next Gen Stats, CC BY-NC 4.0). An AI coding assistant helped write and check the code and edit this text.
