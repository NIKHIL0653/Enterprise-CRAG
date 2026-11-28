# Information Security & Incident Response Protocol

## Incident Severity Classification
- **SEV-1 (Critical):** Active data breach, production outage affecting >25% of users, or compromised production credentials.
- **SEV-2 (High):** Service degradation affecting <25% of users, or unauthorized access attempt blocked at the perimeter.
- **SEV-3 (Low):** Minor policy violation, lost unencrypted corporate accessory, or non-production vulnerability.

## Reporting & Response SLA
1. **Immediate Notification:** Any suspected security incident must be reported in Slack `#incident-response` **within 15 minutes** of discovery.
2. **Formal Ticket:** File a Security Incident Report in Jira (`SEC` project) **within 1 hour** for SEV-1 and SEV-2 events.
3. **Escalation Contacts:** Page the on-call Security Engineer via PagerDuty (`Security-OnCall`); for SEV-1, the **CISO** and **VP of Engineering** must be notified within 30 minutes.

## Access Control & Secret Management
- **Zero Trust ACLs:** All internal documents enforce document-level access control lists (`allowed_emails` and `allowed_domain`) at the database query layer.
- **Secret Rotation:** API keys, database passwords, and service account tokens must be rotated every **90 days** and never committed to Git.
