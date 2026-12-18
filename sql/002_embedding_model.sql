-- sql/002_embedding_model.sql: the model that made each stored revision vector.
-- Run as the migration role (the table owner), after 001. Running it twice raises no error.
--
-- A vector is only comparable with vectors of its own model. Keeping the model next to each vector lets search
-- compare like with like, lets the startup check refuse a server whose configured model differs from the stored
-- ones, and finds the rows to embed again when the model changes.
ALTER TABLE knowledge_revisions ADD COLUMN IF NOT EXISTS emb_model text CHECK (emb_model <> '');

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = 'knowledge_revisions'::regclass AND conname = 'knowledge_revisions_emb_model_chk'
  ) THEN
    ALTER TABLE knowledge_revisions ADD CONSTRAINT knowledge_revisions_emb_model_chk
      CHECK ((emb IS NULL) = (emb_model IS NULL));
  END IF;
END $$;
