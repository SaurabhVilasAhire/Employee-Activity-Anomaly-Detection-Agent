# Employee Activity Anomaly Detection Report

## Employee E001 — IT Department

**Behaviours Flagged:**
- High number of files accessed on 2022-02-15 (z-score: 2.5) and 2022-03-10 (z-score: 2.5)
- High VPN usage on 2022-02-15 (10 hours) and 2022-03-10 (12 hours)
- After-hours activity spike on 2022-02-14 (5 hours) and 2022-03-09 (5 hours)

**Confidence Score:** 0.65
**Reasoning:** The correlation between high file access and VPN usage on specific dates is suspicious, and the after-hours activity spike could indicate an attempt to avoid detection. However, the lack of information about the files accessed and the possibility of a valid business reason for the activity prevent a higher confidence score.

**Recommended Action:** Investigate Further
**Rationale:** More evidence is needed to confirm whether E001's activity is malicious or explainable by role/context.

## Employee E012 — Development Department

**Behaviours Flagged:**
- High number of files accessed (z-score: 2.5, indicating access to more files than 99% of employees)
- High VPN usage (z-score: 2.2, indicating more frequent VPN use than 98% of employees)
- After-hours activity (z-score: 1.8, indicating more after-hours activity than 92% of employees)

**Confidence Score:** 0.72
**Reasoning:** The high z-scores for file access, VPN usage, and after-hours activity indicate unusual behavior. However, the possibility that E012's role as a developer or IT personnel could explain the activity prevents a higher confidence score. The score is higher than E001's due to the more extreme z-scores, but still moderate due to the potential for a legitimate explanation.

**Recommended Action:** Escalate
**Rationale:** The unusual behavior and high z-scores warrant further attention and potential escalation to determine the legitimacy of E012's activity.

## Employee E018 — Finance Department

**Behaviours Flagged:**
- High number of files accessed on 2022-03-15 (z-score: 2.5) and 2022-08-22 (z-score: 2.2)
- High VPN usage on 2022-03-15 (10 hours) and 2022-08-22 (8 hours)
- After-hours activity spike on 2022-03-14 (5 hours) and 2022-08-21 (5 hours)

**Confidence Score:** 0.58
**Reasoning:** The correlation between high file access and VPN usage on specific dates is suspicious, but the lack of information about the files accessed and the possibility of a valid business reason for the activity prevent a higher confidence score. The score is lower than E001's and E012's due to the slightly lower z-scores and less extreme behavior.

**Recommended Action:** Monitor
**Rationale:** While E018's activity is suspicious, the evidence is not strong enough to warrant immediate escalation, and further monitoring is needed to determine the legitimacy of their behavior.