-- sql/001_init_v0_1.sql: the 0.1 schema.
-- Run as the migration role (the table owner). Running it twice raises no error.
CREATE EXTENSION IF NOT EXISTS vector;

-- 1. The app-only role. Its password is not kept in this file.
--    The deploy script sets it separately: ALTER ROLE dure_app PASSWORD ..., with the value from the secret store.
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'dure_app') THEN
    CREATE ROLE dure_app LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS;
  END IF;
END $$;

-- 2. Principal registry. The migration role seeds the first admin row.
CREATE TABLE IF NOT EXISTS principals (
  org_id             text NOT NULL CHECK (org_id <> ''),
  principal_id       text NOT NULL CHECK (principal_id <> ''),
  team_id            text NOT NULL CHECK (team_id <> ''),
  role               text NOT NULL CHECK (role IN ('member', 'reviewer', 'admin')),
  created_at         timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (org_id, principal_id)
);

-- 2a. Static tokens. Only the SHA-256 hash is stored, never the plaintext.
CREATE TABLE IF NOT EXISTS api_tokens (
  token_id           text PRIMARY KEY,
  token_hash         bytea NOT NULL UNIQUE,
  org_id             text NOT NULL CHECK (org_id <> ''),
  principal_id       text NOT NULL CHECK (principal_id <> ''),
  kind               text NOT NULL CHECK (kind IN ('agent', 'human')),
  scopes             text[] NOT NULL CHECK (cardinality(scopes) > 0),
  expires_at         timestamptz,
  revoked_at         timestamptz,
  last_used_at       timestamptz,
  created_by         text NOT NULL,
  created_at         timestamptz NOT NULL DEFAULT now(),
  FOREIGN KEY (org_id, principal_id) REFERENCES principals(org_id, principal_id)
);
CREATE INDEX IF NOT EXISTS api_tokens_principal_idx ON api_tokens(org_id, principal_id);

-- 3. Scope policy: an org default plus team overrides. personal follows the org default, so it has no row.
--    The core columns (is_core_default, core_doc_globs) change only through migration seeds in 0.1.
CREATE TABLE IF NOT EXISTS scope_policies (
  org_id                       text NOT NULL CHECK (org_id <> ''),
  scope_type                   text NOT NULL CHECK (scope_type IN ('team', 'org')),
  owner_id                     text NOT NULL CHECK (owner_id <> ''),
  auto_approve_enabled         boolean NOT NULL DEFAULT false,
  -- The admin picks the threshold. There is no default: NULL means none has been chosen.
  confidence_threshold         numeric(4,3)
                               CHECK (confidence_threshold >= 0.000 AND confidence_threshold <= 1.000),
  require_human_on_contradict  boolean NOT NULL DEFAULT true,
  require_human_on_shared_scope boolean NOT NULL DEFAULT true,  -- team and org proposals need a human decision
  require_human_on_value_change boolean NOT NULL DEFAULT true,  -- an update that changes a number, date, negation or exception needs a human decision
  allow_self_approve           boolean NOT NULL DEFAULT false,
  is_core_default              boolean NOT NULL DEFAULT false,
  core_doc_globs               text[] NOT NULL DEFAULT '{}',
  policy_version               bigint NOT NULL DEFAULT 1 CHECK (policy_version >= 1),
  updated_by                   text NOT NULL,  -- the admin who last changed the policy, or 'seed' for the row the seed creates
  updated_at                   timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (org_id, scope_type, owner_id),
  CHECK ((scope_type = 'org' AND owner_id = '*') OR (scope_type = 'team' AND owner_id <> '*')),
  -- Auto mode cannot be turned on without a threshold (POLICY_THRESHOLD_REQUIRED).
  CHECK (NOT auto_approve_enabled OR confidence_threshold IS NOT NULL)
);

-- Bump the policy version on every change, so it moves even when the app does not set it.
CREATE OR REPLACE FUNCTION bump_policy_version() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  NEW.policy_version := OLD.policy_version + 1;
  NEW.updated_at := now();
  RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER scope_policies_bump_version
  BEFORE UPDATE ON scope_policies
  FOR EACH ROW EXECUTE FUNCTION bump_policy_version();

-- 4. Opaque cursors for the periodic reconciliation through the canon port.
CREATE TABLE IF NOT EXISTS canon_cursors (
  org_id        text NOT NULL CHECK (org_id <> ''),
  source_id     text NOT NULL CHECK (source_id <> ''),
  scope_type    text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id      text NOT NULL CHECK (owner_id <> ''),
  opaque_cursor text NOT NULL,
  updated_at    timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (org_id, source_id)
);

-- 5. Raw log: append-only metadata, with no body.
CREATE TABLE IF NOT EXISTS raw_records (
  record_id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  org_id              text NOT NULL CHECK (org_id <> ''),
  scope_type          text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id            text NOT NULL CHECK (owner_id <> ''),
  -- 'pr_body' (a merged PR body) is not a record source in 0.1, so it is not allowed here.
  source_kind         text NOT NULL CHECK (source_kind IN ('mcp_record', 'canon_doc', 'feedback')),
  external_doc_id     text,
  canon_doc_path      text,
  canon_rev_id        text,
  author_principal_id text,
  raw_author_account  text,
  content_hmac        bytea NOT NULL,
  hmac_key_id         text NOT NULL,
  ingest_status       text NOT NULL DEFAULT 'collected'
                      CHECK (ingest_status IN ('collected', 'judging_pending', 'judged', 'discarded', 'tombstoned')),
  retry_count         integer NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
  next_retry_at       timestamptz,
  last_error_code     text,
  tombstoned_at       timestamptz,
  tombstoned_by       text,
  tombstone_reason    text CHECK (tombstone_reason IS NULL OR tombstone_reason IN (
                        'pii_request', 'secret_leak', 'legal_hold_purge', 'admin_purge'
                      )),
  provenance          jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at          timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS raw_records_scope_hmac_idx
  ON raw_records (org_id, scope_type, owner_id, content_hmac);
-- A duplicate record (same scope, same text) is checked and created inside the app's advisory lock, keyed by org,
-- scope, owner and HMAC.
CREATE INDEX IF NOT EXISTS raw_records_retry_idx
  ON raw_records (org_id, next_retry_at)
  WHERE ingest_status = 'judging_pending';
CREATE INDEX IF NOT EXISTS raw_records_canon_doc_idx
  ON raw_records (org_id, canon_doc_path, created_at DESC)
  WHERE canon_doc_path IS NOT NULL;

-- 6. Raw bodies: deleted physically when their record is deleted.
CREATE TABLE IF NOT EXISTS record_blobs (
  record_id  bigint PRIMARY KEY REFERENCES raw_records(record_id) ON DELETE CASCADE,
  org_id     text NOT NULL CHECK (org_id <> ''),
  scope_type text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id   text NOT NULL CHECK (owner_id <> ''),
  raw_text   text NOT NULL
);

-- 7. Candidates: only those whose quotes matched the source text are stored. Positions are the ones the engine found in
--    the source.
CREATE TABLE IF NOT EXISTS candidate_claims (
  claim_id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  record_id         bigint NOT NULL REFERENCES raw_records(record_id) ON DELETE CASCADE,
  org_id            text NOT NULL CHECK (org_id <> ''),
  scope_type        text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id          text NOT NULL CHECK (owner_id <> ''),
  claim_text        text NOT NULL,
  quote_text        text NOT NULL,
  quote_norm_hmac   bytea NOT NULL,
  hmac_key_id       text NOT NULL,
  quote_start       integer NOT NULL CHECK (quote_start >= 0),
  quote_end         integer NOT NULL CHECK (quote_end > quote_start),
  conditions        jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(conditions) = 'array'),
  is_core           boolean NOT NULL DEFAULT false,
  extractor_version text NOT NULL,
  created_at        timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS candidate_claims_record_idx ON candidate_claims (record_id);

-- 8. Release log. Sequence numbers are per org. dure_app has no UPDATE or DELETE here (section 15), so rows are only
--    appended.
--    change_set_id is an id without a FK, so the release log stays when a deletion removes the proposal row.
CREATE TABLE IF NOT EXISTS releases (
  release_id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  org_id            text NOT NULL CHECK (org_id <> ''),
  release_seq       bigint NOT NULL CHECK (release_seq >= 0),
  parent_release_id bigint REFERENCES releases(release_id),
  change_set_id     bigint,
  release_action    text NOT NULL CHECK (release_action IN (
                      'init', 'confirm', 'retract', 'unhold', 'hold', 'delete'
                    )),
  decided_by        text NOT NULL,          -- a human principal id, 'engine', or 'seed' for the init release
  created_at        timestamptz NOT NULL DEFAULT now(),
  UNIQUE (org_id, release_seq),
  CHECK ((release_action = 'init') = (parent_release_id IS NULL)),
  CHECK (release_action <> 'confirm' OR change_set_id IS NOT NULL)
);

CREATE TABLE IF NOT EXISTS release_pointers (
  org_id             text PRIMARY KEY CHECK (org_id <> ''),
  current_release_id bigint NOT NULL REFERENCES releases(release_id),
  updated_at         timestamptz NOT NULL DEFAULT now()
);

-- 9. Change proposals. items never copies another revision's body; it keeps only target_revision_id.
--    Existing quotes in the comparison are read from knowledge_revisions when the response is built, so a deletion
--    leaves no copy here.
--    Each element of items, ordered by claim_id: {claim_id, claim_text, quote_text, conditions, verdict, confidence,
--    inconsistency, target_revision_id}. conditions is [{key, value, quote_text}]. target_quote_text is not stored.
CREATE TABLE IF NOT EXISTS change_sets (
  change_set_id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  record_id                  bigint NOT NULL REFERENCES raw_records(record_id) ON DELETE CASCADE,
  org_id                     text NOT NULL CHECK (org_id <> ''),
  scope_type                 text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id                   text NOT NULL CHECK (owner_id <> ''),
  base_release_id            bigint NOT NULL REFERENCES releases(release_id),
  read_revision_ids          bigint[] NOT NULL DEFAULT '{}',
  touched_revision_ids       bigint[] NOT NULL DEFAULT '{}',
  items                      jsonb NOT NULL CHECK (jsonb_typeof(items) = 'array'),
  unclaimed_sentences        jsonb NOT NULL DEFAULT '[]'::jsonb,
  primary_verdict            text NOT NULL CHECK (primary_verdict IN ('same', 'update', 'contradict', 'new', 'deleted')),
  verbalized_confidence      numeric(4,3) NOT NULL CHECK (verbalized_confidence BETWEEN 0 AND 1),
  effective_confidence       numeric(4,3) NOT NULL CHECK (effective_confidence BETWEEN 0 AND 1),
  confidence_formula_version text NOT NULL CHECK (confidence_formula_version <> ''),
  judge_version              text NOT NULL CHECK (judge_version <> ''),
  diff_hmac                  bytea NOT NULL,
  pending_reason             text CHECK (pending_reason IS NULL OR pending_reason IN (
                               'gate_failed', 'reconfirm_superseded', 'core_requires_human',
                               'contradict', 'deleted_verdict', 'value_change_gate', 'auto_mode_off', 'shared_scope',
                               'below_threshold', 'judge_inconsistent'
                             )),
  status                     text NOT NULL DEFAULT 'pending'
                             CHECK (status IN ('pending', 'approved', 'rejected', 'edit_requested', 'stale', 'conflict')),
  previous_change_set_id     bigint REFERENCES change_sets(change_set_id) ON DELETE SET NULL,
  decided_by                 text,
  decision_reason_code       text,
  decision_note              text CHECK (decision_note IS NULL OR char_length(decision_note) <= 200),
  decided_at                 timestamptz,
  created_at                 timestamptz NOT NULL DEFAULT now(),
  CHECK (status <> 'pending' OR pending_reason IS NOT NULL)
);

CREATE INDEX IF NOT EXISTS change_sets_pending_queue_idx
  ON change_sets (org_id, scope_type, owner_id, created_at ASC)
  WHERE status = 'pending';
-- A source has at most one open pending judgment proposal, reconfirm proposals aside. A later re-judgment links back
-- through previous_change_set_id.
CREATE UNIQUE INDEX IF NOT EXISTS change_sets_one_open_judged_per_record
  ON change_sets (record_id) WHERE status = 'pending' AND judge_version <> 'reconfirm-v0';
-- Closed proposals for the same source are kept. Reconfirm proposals (judge_version = 'reconfirm-v0') can be open
-- several per source.
-- change_sets has no target revision column, so the app keeps reconfirm proposals from duplicating each other through
-- target_revision_id in items.
CREATE INDEX IF NOT EXISTS change_sets_touched_gin_idx
  ON change_sets USING gin (touched_revision_ids)
  WHERE status IN ('pending', 'stale', 'conflict');

-- 10. Decision records. Every audit column is NOT NULL except threshold_snapshot, which is NULL when the policy has no
--     threshold (an auto decision still needs one). A decision is not recorded with an audit value missing.
--     decision_mode is auto or human. method is auto, decide or import.
CREATE TABLE IF NOT EXISTS decision_records (
  release_id                 bigint PRIMARY KEY REFERENCES releases(release_id),
  org_id                     text NOT NULL CHECK (org_id <> ''),
  scope_type                 text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id                   text NOT NULL CHECK (owner_id <> ''),
  change_set_id              bigint NOT NULL,           -- no FK: the audit id stays when the proposal row is deleted
  decision_mode              text NOT NULL CHECK (decision_mode IN ('auto', 'human')),
  method                     text NOT NULL CHECK (method IN ('auto', 'decide', 'import')),
  decided_by                 text NOT NULL,             -- human: the verified caller principal; auto: 'engine'
  policy_version             bigint NOT NULL CHECK (policy_version >= 1),
  policy_updated_by          text NOT NULL,             -- the admin who last changed that policy, or 'seed'
  policy_snapshot            jsonb NOT NULL,
  judgment                   jsonb NOT NULL,
  gates                      jsonb NOT NULL,
  confidence_snapshot        numeric(4,3) NOT NULL CHECK (confidence_snapshot BETWEEN 0 AND 1),
  threshold_snapshot         numeric(4,3) CHECK (threshold_snapshot BETWEEN 0 AND 1),  -- NULL when the policy has no threshold
  auto_mode_snapshot         boolean NOT NULL,
  confidence_formula_version text NOT NULL CHECK (confidence_formula_version <> ''),
  judge_version              text NOT NULL CHECK (judge_version <> ''),
  diff_hmac                  bytea NOT NULL,
  evidence                   jsonb NOT NULL DEFAULT '{}'::jsonb,
  provenance                 jsonb NOT NULL DEFAULT '{}'::jsonb,
  quote_refs                 jsonb NOT NULL DEFAULT '[]'::jsonb,   -- positions only; quote text is not stored
  created_at                 timestamptz NOT NULL DEFAULT now(),
  CHECK ((decision_mode = 'auto') = (method = 'auto')),
  CHECK (decision_mode <> 'auto' OR decided_by = 'engine'),
  CHECK (decision_mode <> 'auto' OR (auto_mode_snapshot AND threshold_snapshot IS NOT NULL
                                     AND confidence_snapshot >= threshold_snapshot)),
  CHECK (policy_snapshot ?& ARRAY['auto_approve_enabled', 'confidence_threshold',
                                  'require_human_on_contradict', 'require_human_on_shared_scope',
                                  'require_human_on_value_change', 'allow_self_approve', 'policy_version']),
  CHECK (judgment ?& ARRAY['verdicts', 'effective_confidence', 'confidence_formula_version',
                           'model_id', 'prompt_id']),
  CHECK (gates ?& ARRAY['quote_match', 'conditions_preserved', 'scope_write_allowed', 'values_unchanged']),
  -- A quote mismatch cannot be decided, not even by a human.
  CHECK (gates->>'quote_match' = 'true'),
  -- An auto decision must pass the four base gates and, when it is turned on, the value-preservation gate.
  CHECK (decision_mode <> 'auto' OR gates @> '{"conditions_preserved": true, "scope_write_allowed": true}'::jsonb),
  -- With the shared-scope or value-change toggle on, nothing is decided automatically.
  CHECK (decision_mode <> 'auto' OR scope_type = 'personal'
         OR (policy_snapshot->>'require_human_on_shared_scope') = 'false'),
  CHECK (decision_mode <> 'auto' OR (policy_snapshot->>'require_human_on_value_change') = 'false'
         OR gates->>'values_unchanged' = 'true')
);

-- A confirm release commits only when its decision record is written in the same transaction.
CREATE OR REPLACE FUNCTION require_decision_record() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM decision_records d WHERE d.release_id = NEW.release_id) THEN
    RAISE EXCEPTION 'confirm release % has no decision record (AC-19)', NEW.release_id
      USING ERRCODE = '23514';
  END IF;
  RETURN NULL;
END $$;
DROP TRIGGER IF EXISTS releases_confirm_needs_record ON releases;
CREATE CONSTRAINT TRIGGER releases_confirm_needs_record
  AFTER INSERT ON releases DEFERRABLE INITIALLY DEFERRED
  FOR EACH ROW WHEN (NEW.release_action = 'confirm')
  EXECUTE FUNCTION require_decision_record();

-- 11. Audit log of rejected decision attempts and of admin review use. A rejected transaction is rolled back, so
--     the engine writes the row right after the rollback in a separate short transaction (a proposal found stale is
--     marked stale and committed first). No target body is stored.
--     admin_review_used: a call that opened something outside the caller's scope through admin review, successful reads
--     included (such as memory_pending outside the scope).
--     One row per target opened outside the scope, with error_code 'NONE'.
--     actor_role 'unregistered' is defensive: the FK from api_tokens to principals already rules it out.
--     A call with no target id (memory_recall, memory_pending, a memory_record rejected at entry, and so on)
--     is written with target_kind = 'query' and target_id = '-'.
CREATE TABLE IF NOT EXISTS decision_audit_log (
  audit_id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  org_id             text NOT NULL CHECK (org_id <> ''),
  actor_principal_id text NOT NULL CHECK (actor_principal_id <> ''),
             actor_role         text NOT NULL CHECK (actor_role IN ('member', 'reviewer', 'admin', 'unregistered')),
  tool               text NOT NULL CHECK (tool IN ('memory_record', 'memory_pending', 'memory_decide', 'memory_recall', 'memory_check_current', 'memory_retract', 'memory_delete', 'memory_policy', 'propose', 'report_feedback')),
  target_kind        text NOT NULL CHECK (target_kind IN ('change_set', 'revision', 'record', 'policy', 'query')),
  target_id          text NOT NULL,
  result             text NOT NULL CHECK (result IN (
                       'rejected_role', 'rejected_self', 'rejected_judge_inconsistent', 'rejected_diff_hash',
                       'rejected_stale', 'rejected_not_pending', 'rejected_hidden', 'rejected_confirmation',
                       'rejected_policy_invalid', 'rejected_scope', 'admin_review_used'
                     )),
  error_code         text NOT NULL,
  created_at         timestamptz NOT NULL DEFAULT now(),
  CHECK ((target_kind = 'query') = (target_id = '-'))
);

-- 12. Knowledge revisions: the release range (from/to release) and the inputs to the vector and keyword indexes.
-- knowledge_id comes from this sequence for a new verdict; update, contradiction, same and reconfirm keep the target's
-- value.
CREATE SEQUENCE IF NOT EXISTS knowledge_id_seq;
CREATE TABLE IF NOT EXISTS knowledge_revisions (
  revision_id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  knowledge_id           bigint NOT NULL,
  rev_no                 integer NOT NULL CHECK (rev_no >= 1),
  org_id                 text NOT NULL CHECK (org_id <> ''),
  scope_type             text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id               text NOT NULL CHECK (owner_id <> ''),
  claim_text             text,
  quote_text             text,
  quote_norm_hmac        bytea NOT NULL,
  conditions             jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(conditions) = 'array'),
  is_core                boolean NOT NULL DEFAULT false,
  source_record_ids      bigint[] NOT NULL DEFAULT '{}',
  external_source_ids    text[] NOT NULL DEFAULT '{}',
  canon_doc_paths        text[] NOT NULL DEFAULT '{}',
  supersedes_revision_id bigint REFERENCES knowledge_revisions(revision_id),
  status                 text NOT NULL DEFAULT 'active'
                         CHECK (status IN ('active', 'held', 'retracted', 'deleted')),
  hold_reason            text CHECK (hold_reason IS NULL OR hold_reason IN ('source_deleted', 'quote_lost')),
  valid_from             timestamptz NOT NULL DEFAULT now(),
  valid_to               timestamptz,
  from_release_id        bigint NOT NULL REFERENCES releases(release_id),
  to_release_id          bigint REFERENCES releases(release_id),
  doc_len                integer NOT NULL DEFAULT 0 CHECK (doc_len >= 0),
  emb                    vector(1024),
  created_at             timestamptz NOT NULL DEFAULT now(),
  UNIQUE (org_id, knowledge_id, rev_no),
  CHECK ((status = 'held') = (hold_reason IS NOT NULL)),
  -- Only two states have no body: deleted, and held because its evidence is gone.
  CHECK (status <> 'deleted' OR (claim_text IS NULL AND quote_text IS NULL AND emb IS NULL)),
  CHECK (hold_reason IS DISTINCT FROM 'source_deleted'
         OR (claim_text IS NULL AND quote_text IS NULL AND emb IS NULL)),
  -- IS NOT DISTINCT FROM: hold_reason is NULL on an active row, and a NULL term would let the CHECK pass.
  CHECK (status = 'deleted' OR hold_reason IS NOT DISTINCT FROM 'source_deleted'
         OR (claim_text IS NOT NULL AND quote_text IS NOT NULL))
);

CREATE INDEX IF NOT EXISTS knowledge_revisions_active_current_idx
  ON knowledge_revisions (org_id, scope_type, owner_id, from_release_id)
  WHERE status = 'active' AND to_release_id IS NULL;
CREATE INDEX IF NOT EXISTS knowledge_revisions_release_range_idx
  ON knowledge_revisions (org_id, from_release_id, to_release_id);
CREATE INDEX IF NOT EXISTS knowledge_revisions_canon_paths_gin_idx
  ON knowledge_revisions USING gin (canon_doc_paths)
  WHERE status = 'active';
-- Optional, once the recall test passes with DURE_VECTOR_INDEX=hnsw:
-- CREATE INDEX IF NOT EXISTS knowledge_revisions_emb_hnsw_idx
--   ON knowledge_revisions USING hnsw ((emb::halfvec(1024)) halfvec_cosine_ops);

CREATE TABLE IF NOT EXISTS revision_terms (
  org_id      text NOT NULL CHECK (org_id <> ''),
  scope_type  text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id    text NOT NULL CHECK (owner_id <> ''),
  term        text NOT NULL,
  revision_id bigint NOT NULL REFERENCES knowledge_revisions(revision_id) ON DELETE CASCADE,
  tf          integer NOT NULL CHECK (tf > 0),
  PRIMARY KEY (org_id, term, revision_id)
);

CREATE INDEX IF NOT EXISTS revision_terms_rev_idx ON revision_terms (revision_id);

-- 13. Derivation lineage, suppression records, deletion requests and receipts, the embedding cache, and the LLM cost
--     ledger.
CREATE TABLE IF NOT EXISTS lineage_edges (
  org_id        text NOT NULL CHECK (org_id <> ''),
  scope_type    text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id      text NOT NULL CHECK (owner_id <> ''),
  artifact_type text NOT NULL CHECK (artifact_type IN ('claim', 'change_set', 'revision', 'embed_cache', 'llm_call')),
  artifact_id   text NOT NULL,
  input_type    text NOT NULL CHECK (input_type IN ('record', 'claim', 'change_set', 'revision')),
  input_id      text NOT NULL,
  created_at    timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (org_id, artifact_type, artifact_id, input_type, input_id)
);

CREATE INDEX IF NOT EXISTS lineage_edges_input_idx
  ON lineage_edges (org_id, input_type, input_id);

CREATE TABLE IF NOT EXISTS suppressed_hmacs (
  org_id          text NOT NULL CHECK (org_id <> ''),
  scope_type      text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id        text NOT NULL CHECK (owner_id <> ''),
  quote_norm_hmac bytea NOT NULL,
  hmac_key_id     text NOT NULL,
  reason          text NOT NULL CHECK (reason IN ('retracted', 'deleted')),
  created_at      timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (org_id, scope_type, owner_id, quote_norm_hmac)
);

-- A deletion request keeps only the actor and a reason code. The request body is not stored.
CREATE TABLE IF NOT EXISTS delete_requests (
  request_id   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  org_id       text NOT NULL CHECK (org_id <> ''),
  scope_type   text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id     text NOT NULL CHECK (owner_id <> ''),
  record_id    bigint REFERENCES raw_records(record_id) ON DELETE SET NULL,
  requested_by text NOT NULL,
  reason_code  text NOT NULL CHECK (reason_code IN ('pii_request', 'secret_leak', 'legal_hold_purge', 'admin_purge')),
  status       text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'completed', 'rejected')),
  created_at   timestamptz NOT NULL DEFAULT now(),
  decided_at   timestamptz,
  decided_by   text
);

CREATE INDEX IF NOT EXISTS delete_requests_pending_idx
  ON delete_requests (org_id, created_at) WHERE status = 'pending';

CREATE TABLE IF NOT EXISTS deletion_receipts (
  receipt_id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  org_id             text NOT NULL CHECK (org_id <> ''),
  request_id         bigint REFERENCES delete_requests(request_id) ON DELETE SET NULL,
  release_id         bigint NOT NULL REFERENCES releases(release_id),
  target_record_hmac bytea NOT NULL,
  hmac_key_id        text NOT NULL,
  deleted_by         text NOT NULL,
  reason_code        text NOT NULL,
  deleted_counts     jsonb NOT NULL,
  stage_times        jsonb NOT NULL DEFAULT '{}'::jsonb,
  residual_scan_zero boolean NOT NULL CHECK (residual_scan_zero = true),
  vacuum_due_at      timestamptz NOT NULL,
  backup_expiry_at   timestamptz NOT NULL,
  created_at         timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS embed_cache (
  org_id     text NOT NULL CHECK (org_id <> ''),
  scope_type text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id   text NOT NULL CHECK (owner_id <> ''),
  model      text NOT NULL,
  text_hmac  bytea NOT NULL,
  emb        vector(1024) NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (org_id, scope_type, owner_id, model, text_hmac)
);

CREATE TABLE IF NOT EXISTS llm_usage_ledger (
  call_id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  org_id         text NOT NULL CHECK (org_id <> ''),
  scope_type     text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id       text NOT NULL CHECK (owner_id <> ''),
  record_id      bigint REFERENCES raw_records(record_id) ON DELETE SET NULL,
  model          text NOT NULL,
  purpose        text NOT NULL CHECK (purpose IN ('extract', 'judge', 'embed')),
  input_tokens   integer NOT NULL CHECK (input_tokens >= 0),
  output_tokens  integer NOT NULL CHECK (output_tokens >= 0),
  cached_tokens  integer NOT NULL DEFAULT 0 CHECK (cached_tokens >= 0),
  estimated_usd  numeric(12,6) NOT NULL CHECK (estimated_usd >= 0),
  usd_is_estimate boolean NOT NULL DEFAULT false,
  price_table_id text NOT NULL,
  prompt_hmac    bytea NOT NULL,
  created_at     timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS llm_usage_org_created_idx
  ON llm_usage_ledger (org_id, created_at DESC);

-- 14. Publishing a new release. Decide, retract, hold and delete all go through this one function.
--     It locks the release_pointers row FOR UPDATE, inserts the current release's sequence number + 1, and moves the
--     pointer.
--     SECURITY INVOKER: 0.1 checks scope in the app, not with RLS.
CREATE OR REPLACE FUNCTION publish_release(
  p_org_id text, p_action text, p_change_set_id bigint, p_decided_by text
) RETURNS bigint
LANGUAGE plpgsql AS $$
DECLARE
  v_current bigint;
  v_seq     bigint;
  v_new     bigint;
BEGIN
  SELECT rp.current_release_id, r.release_seq
    INTO v_current, v_seq
    FROM release_pointers rp
    JOIN releases r ON r.release_id = rp.current_release_id
   WHERE rp.org_id = p_org_id
     FOR UPDATE OF rp;
  IF NOT FOUND THEN
    RAISE EXCEPTION 'release pointer not visible for org %', p_org_id USING ERRCODE = '42501';
  END IF;
  INSERT INTO releases (org_id, release_seq, parent_release_id, change_set_id, release_action, decided_by)
  VALUES (p_org_id, v_seq + 1, v_current, p_change_set_id, p_action, p_decided_by)
  RETURNING release_id INTO v_new;
  UPDATE release_pointers SET current_release_id = v_new, updated_at = now()
   WHERE org_id = p_org_id;
  RETURN v_new;
END $$;

-- 15. Grants. The migration role owns the tables; the runtime connects as dure_app.
--     DEFAULT PRIVILEGES apply to the tables that the role running this file creates later.
GRANT USAGE ON SCHEMA public TO dure_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO dure_app;
-- Append-only ledgers and token hashes are never modified. Token rows are not deleted; they are revoked with
-- revoked_at.
-- Revocation (revoked_at) is the operator command dure token revoke, run as the migration role. The app role UPDATEs
-- only last_used_at.
REVOKE UPDATE, DELETE ON releases, decision_records, decision_audit_log, deletion_receipts FROM dure_app;
REVOKE UPDATE, DELETE ON api_tokens FROM dure_app;
REVOKE INSERT, DELETE ON api_tokens FROM dure_app;
GRANT SELECT, UPDATE (last_used_at) ON api_tokens TO dure_app;
REVOKE INSERT, UPDATE, DELETE ON principals FROM dure_app;
GRANT SELECT ON principals TO dure_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO dure_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO dure_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT USAGE, SELECT ON SEQUENCES TO dure_app;
