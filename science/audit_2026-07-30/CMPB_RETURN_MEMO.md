# CMPB return decision memo

**Status:** Prepare only — do **not** contact CMPB or submit until you decide.

## Question

Should the rebuilt Study 2 methods paper return to *Computer Methods and Programs in Biomedicine* after author-requested withdrawal of **CMPB-D-26-05600**?

## Official Elsevier guidance (verified 2026-07-30)

From Elsevier Editorial Manager help:

- Withdrawal removes the submission from consideration; the record can remain in EM.
- During a retention period, the Journal Office may **reinstate** a withdrawn submission upon request; after that period only metadata may remain.
- If reinstated, the submission appears under “Submissions Requiring Revision.”
- The journal may instead request a **new manuscript** submission.

Sources:

- https://www.elsevier.support/publishing/answer/how-can-i-withdraw-my-manuscript-in-editorial-manager
- https://www.elsevier.support/publishing/answer/how-do-i-submit-a-manuscript-in-editorial-manager
- https://www.sciencedirect.com/journal/computer-methods-and-programs-in-biomedicine/publish/guide-for-authors

There is **no** CMPB-specific public rule that automatically erases prior-submission history after a rebuild. Disclosure of the prior ID is strongly advisable.

## Recommendation

1. **Contact CMPB first** from the withdrawn manuscript record (or journal office email).
2. Ask whether they prefer **reinstatement** of CMPB-D-26-05600 or a **new submission**.
3. State that the scientific record was substantially rebuilt after audit.
4. Do **not** upload as an ordinary revision unless the record is reopened.
5. If directed to submit anew, use “Submit New Manuscript” and disclose the prior ID in the cover letter.

## Fit assessment

**Plausible if framed as:** leakage-free nested evaluation methodology for multi-modal classical classifiers, with open audited artifacts.

**Weak if framed as:** high TCGA accuracy with off-the-shelf LR/RF/XGBoost/LightGBM and internal validation only.

Desk-rejection risk remains meaningful unless the methods contribution is foregrounded.

## Draft journal-office message

```text
Subject: Guidance after withdrawal of CMPB-D-26-05600 — reinstatement vs new submission

Dear Editors / Journal Office,

I am writing regarding manuscript CMPB-D-26-05600, which I withdrew after an
author-requested internal reproducibility audit. The withdrawal was not due to
editorial rejection.

I have since substantially rebuilt the work:
- corrected the Study 2 evaluation pipeline (train-only feature selection and
  scaling; nested cross-validation of the full selection procedure);
- removed unsupported deep-learning baselines and related statistical/theory claims;
- retired a legacy imbalance stress test that could not be tied to the Study 2
  matrices;
- removed the prior Study 1 analysis from the manuscript scope;
- regenerated figures and artifacts from audited outputs only.

The rebuilt manuscript focuses on leakage-free evaluation methodology for
classical multi-modal TCGA classifiers, with open code and audited release
artifacts on GitHub.

Could you please advise whether you prefer to reinstate CMPB-D-26-05600 for
revision, or whether I should submit the rebuilt manuscript as a new submission?
I will follow your preferred route and will disclose the prior manuscript ID
transparently.

Thank you for your guidance.

Sincerely,
R. Craig Stillwell, PhD
craig.stillwell@gmail.com
```

## Decision (to be filled later)

- [ ] Reinstate prior record
- [ ] New submission to CMPB
- [ ] Submit elsewhere
- [ ] Hold
