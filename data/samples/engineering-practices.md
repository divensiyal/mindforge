# Helix Robotics: Engineering Practices

Every code change must be reviewed by at least 2 engineers before it is merged. Changes to the Atlas firmware also need approval from the Firmware Lead.

The main branch must always be deployable. Feature work happens on short-lived branches that should be merged within 3 days. Branches older than 14 days are deleted automatically.

Unit test coverage must stay above 80 percent for every service. The Sentinel pipeline blocks any merge that lowers coverage below this threshold.

Production deployments happen on Tuesdays and Thursdays between 11 AM and 3 PM. Deployments are frozen during the last 5 working days of each quarter.

Incidents are classified from Sev1 to Sev4. A Sev1 incident must be acknowledged within 15 minutes and requires a written postmortem within 5 working days.

The on-call rotation changes every Monday at 10 AM. Each engineer is on call for 1 week at a time and receives an on-call allowance of 4000 rupees per week.

New engineers are assigned an Onboarding Buddy for their first 60 days. The first production deployment by a new engineer must be paired with their Onboarding Buddy.
