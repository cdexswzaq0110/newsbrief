-- 查證紀錄本。DuckDB 和 PostgreSQL 共用這一份，所以只用兩邊都有的語法。

-- 公告的每一個版本。同一個網址改過內容，就多一列，舊的不覆蓋。
CREATE TABLE IF NOT EXISTS documents (
    id         VARCHAR PRIMARY KEY,
    url        VARCHAR NOT NULL,
    version    INTEGER NOT NULL,
    publisher  VARCHAR NOT NULL,
    kind       VARCHAR NOT NULL CHECK (kind IN ('official', 'media')),
    title      VARCHAR NOT NULL,
    published  DATE NOT NULL,
    first_seen TIMESTAMPTZ NOT NULL,
    last_seen  TIMESTAMPTZ NOT NULL,
    body       VARCHAR NOT NULL,
    UNIQUE (url, version)
);

-- 記者按一次「查證」就是一列。
CREATE TABLE IF NOT EXISTS checks (
    id       VARCHAR PRIMARY KEY,
    created  TIMESTAMPTZ NOT NULL,
    as_of    DATE NOT NULL,
    model    VARCHAR NOT NULL,
    seconds  DOUBLE PRECISION NOT NULL
);

-- 每一句主張的系統判定，以及當時根據哪一份公告的哪一版。
CREATE TABLE IF NOT EXISTS verdicts (
    id          VARCHAR PRIMARY KEY,
    check_id    VARCHAR NOT NULL REFERENCES checks (id),
    position    INTEGER NOT NULL,
    claim       VARCHAR NOT NULL,
    verdict     VARCHAR NOT NULL CHECK (verdict IN ('支持', '矛盾', '證據不足')),
    support     DOUBLE PRECISION NOT NULL,
    refute      DOUBLE PRECISION NOT NULL,
    reason      VARCHAR NOT NULL,
    document_id VARCHAR,
    passage     VARCHAR
);

-- 記者的最後決定。系統判錯了，這裡就是最珍貴的教材。
CREATE TABLE IF NOT EXISTS reviews (
    id         VARCHAR PRIMARY KEY,
    verdict_id VARCHAR NOT NULL REFERENCES verdicts (id),
    created    TIMESTAMPTZ NOT NULL,
    decision   VARCHAR NOT NULL CHECK (decision IN ('支持', '矛盾', '證據不足')),
    note       VARCHAR NOT NULL,
    seconds    DOUBLE PRECISION
);

-- 每次收公告，每個網站記一列。沒有這張表，就分不出「今天沒有新公告」和「收公告的程式壞了」。
CREATE TABLE IF NOT EXISTS runs (
    id      VARCHAR PRIMARY KEY,
    created TIMESTAMPTZ NOT NULL,
    site    VARCHAR NOT NULL,
    pages   INTEGER NOT NULL,
    failed  INTEGER NOT NULL,
    added   INTEGER NOT NULL
);

-- 每一段公告的向量，算一次要不少時間。存在這裡，服務重開或多開一台時直接拿來用。fingerprint 是段落內容的雜湊值。
CREATE TABLE IF NOT EXISTS vectors (
    model       VARCHAR NOT NULL,
    fingerprint VARCHAR NOT NULL,
    vector      BYTEA NOT NULL,
    PRIMARY KEY (model, fingerprint)
);

-- 警報。從亮燈到解除是同一列，所以持續亮著時不會每小時再吵一次。
CREATE TABLE IF NOT EXISTS alerts (
    id      VARCHAR PRIMARY KEY,
    name    VARCHAR NOT NULL,
    level   VARCHAR NOT NULL CHECK (level IN ('紅', '黃')),
    message VARCHAR NOT NULL,
    opened  TIMESTAMPTZ NOT NULL,
    closed  TIMESTAMPTZ
);

-- 每筆判定配上記者最後一次的決定。沒有覆核的，decision 是空的。
CREATE OR REPLACE VIEW answers AS
SELECT c.created, c.seconds, c.model, v.id, v.check_id, v.claim, v.verdict, v.document_id, r.decision, r.seconds AS review_seconds
FROM verdicts AS v
JOIN checks AS c ON c.id = v.check_id
LEFT JOIN (SELECT *, row_number() OVER (PARTITION BY verdict_id ORDER BY created DESC) AS newest FROM reviews) AS r
  ON r.verdict_id = v.id AND r.newest = 1;

-- 每天一列，總覽頁和 Power BI 共用。指標只在這裡定義一次，兩邊的數字才不會打架。
CREATE OR REPLACE VIEW daily AS
SELECT CAST(created AT TIME ZONE 'Asia/Taipei' AS DATE) AS day,
       count(*) AS claims,
       count(decision) AS reviewed,
       sum(CASE WHEN decision = verdict THEN 1 ELSE 0 END) AS agreed,
       sum(CASE WHEN verdict = '矛盾' AND decision = '矛盾' THEN 1 ELSE 0 END) AS caught,
       sum(CASE WHEN verdict = '支持' AND decision <> '支持' THEN 1 ELSE 0 END) AS false_support
FROM answers GROUP BY 1;

-- 還亮著的警報
CREATE OR REPLACE VIEW open_alerts AS SELECT * FROM alerts WHERE closed IS NULL;
