# Security policy

Report suspected vulnerabilities privately to **security@seldon-ai.com**. Include
the compiler and runtime versions, affected boundary, and a minimal reproduction
using synthetic data. Do not open a public issue containing credentials, customer
data, or an unpatched exploit. Never include live API keys or a customer's local
run database in a report.

This project is currently a preview. Security fixes target the latest preview;
there is no promised support window for older previews.

The compiler runs locally with the permissions of its operator. Treat model
responses, datasets, artifacts, and imported configuration as untrusted inputs.
Configure only endpoints and credential references you control. Network trust
policy belongs to operator configuration, not to datasets or generated plans.
Local evidence may contain your inputs and outputs: protect and delete it under
your own retention policy. Artifact hashes detect changes; they do not establish
the identity or trustworthiness of a publisher.
