//! CRLEM-v2 deterministic UI Finite-State Machine (UI-FSM) store.
//!
//! Keyed strictly on `(app_id, target_subtree_role, accessible_name, semantic_ancestor_path)`
//! — never full-tree hashes or raw `(x, y)` coordinates ([G20]).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_64;

pub const SQLITE_SCHEMA_DDL: &str = "\
CREATE TABLE IF NOT EXISTS ui_fsm_records (
    key_hash TEXT PRIMARY KEY,
    app_id TEXT NOT NULL,
    target_subtree_role TEXT NOT NULL,
    accessible_name TEXT NOT NULL,
    semantic_ancestor_path_json TEXT NOT NULL,
    action_class TEXT NOT NULL,
    action_verb TEXT NOT NULL,
    expected_post_aria TEXT NOT NULL,
    expected_post_url_prefix TEXT,
    hits INTEGER NOT NULL DEFAULT 0,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    quarantined INTEGER NOT NULL DEFAULT 0
);";

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SemanticTargetKey {
    pub app_id: String,
    pub target_subtree_role: String,
    pub accessible_name: String,
    pub semantic_ancestor_path: Vec<String>,
}

impl SemanticTargetKey {
    pub fn key_hash(&self) -> String {
        let mut buf = Vec::with_capacity(128);
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u32).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        push_str(&mut buf, &self.app_id);
        push_str(&mut buf, &self.target_subtree_role);
        push_str(&mut buf, &self.accessible_name);
        buf.extend_from_slice(&(self.semantic_ancestor_path.len() as u32).to_le_bytes());
        for seg in &self.semantic_ancestor_path {
            push_str(&mut buf, seg);
        }
        format!("{:016x}", xxh3_64(&buf))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiActionClass {
    IdempotentNavOrFocus,
    StateMutating,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionabilitySnapshot {
    pub match_count: usize,
    pub visible: bool,
    pub stable_frames: u32,
    pub receives_events: bool,
    pub enabled: bool,
    pub not_inert: bool,
}

impl ActionabilitySnapshot {
    pub const fn is_actionable(&self) -> bool {
        self.match_count == 1
            && self.visible
            && self.stable_frames >= 2
            && self.receives_events
            && self.enabled
            && self.not_inert
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FsmRecord {
    pub key: SemanticTargetKey,
    pub action_class: UiActionClass,
    pub action_verb: String,
    pub expected_post_aria: String,
    pub expected_post_url_prefix: Option<String>,
    pub hits: u64,
    pub consecutive_failures: u32,
    pub quarantined: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoFireDecision {
    Fire,
    SkipNotFound,
    SkipQuarantined,
    SkipNonIdempotent,
    SkipPreconditionFailed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PostActionDiff {
    Verified,
    NoChange,
    UnexpectedTransition,
}

#[derive(Default, Debug)]
pub struct UiFsmStore {
    records: HashMap<String, FsmRecord>,
    quarantine_after_failures: u32,
}

impl UiFsmStore {
    pub fn new(quarantine_after_failures: u32) -> Self {
        Self {
            records: HashMap::new(),
            quarantine_after_failures: quarantine_after_failures.max(1),
        }
    }

    pub fn upsert(&mut self, record: FsmRecord) -> String {
        let hash = record.key.key_hash();
        self.records.insert(hash.clone(), record);
        hash
    }

    pub fn evaluate_autofire(
        &self,
        key: &SemanticTargetKey,
        snapshot: ActionabilitySnapshot,
    ) -> (AutoFireDecision, Option<&FsmRecord>) {
        let hash = key.key_hash();
        let Some(rec) = self.records.get(&hash) else {
            return (AutoFireDecision::SkipNotFound, None);
        };
        if &rec.key != key {
            return (AutoFireDecision::SkipNotFound, None);
        }
        if rec.quarantined {
            return (AutoFireDecision::SkipQuarantined, Some(rec));
        }
        if rec.action_class != UiActionClass::IdempotentNavOrFocus {
            return (AutoFireDecision::SkipNonIdempotent, Some(rec));
        }
        if !snapshot.is_actionable() {
            return (AutoFireDecision::SkipPreconditionFailed, Some(rec));
        }
        (AutoFireDecision::Fire, Some(rec))
    }

    pub fn record_post_action(
        &mut self,
        key: &SemanticTargetKey,
        before_aria: &str,
        after_aria: &str,
        after_url: Option<&str>,
    ) -> PostActionDiff {
        let hash = key.key_hash();
        let Some(rec) = self.records.get_mut(&hash) else {
            return PostActionDiff::UnexpectedTransition;
        };
        if &rec.key != key {
            return PostActionDiff::UnexpectedTransition;
        }
        if before_aria == after_aria && rec.expected_post_url_prefix.is_none() {
            rec.consecutive_failures += 1;
            if rec.consecutive_failures >= self.quarantine_after_failures {
                rec.quarantined = true;
            }
            return PostActionDiff::NoChange;
        }
        let aria_ok = after_aria.contains(&rec.expected_post_aria);
        let url_ok = match (&rec.expected_post_url_prefix, after_url) {
            (Some(prefix), Some(actual)) => actual.starts_with(prefix),
            (Some(_), None) => false,
            (None, _) => true,
        };
        if aria_ok && url_ok {
            rec.hits += 1;
            rec.consecutive_failures = 0;
            PostActionDiff::Verified
        } else {
            rec.consecutive_failures += 1;
            if rec.consecutive_failures >= self.quarantine_after_failures {
                rec.quarantined = true;
            }
            PostActionDiff::UnexpectedTransition
        }
    }

    pub fn to_jsonl(&self) -> Result<String, serde_json::Error> {
        let mut lines = Vec::with_capacity(self.records.len());
        for rec in self.records.values() {
            lines.push(serde_json::to_string(rec)?);
        }
        Ok(lines.join("\n"))
    }

    pub fn from_jsonl(
        raw: &str,
        quarantine_after_failures: u32,
    ) -> Result<Self, serde_json::Error> {
        let mut store = Self::new(quarantine_after_failures);
        for line in raw.lines().filter(|l| !l.trim().is_empty()) {
            let rec: FsmRecord = serde_json::from_str(line)?;
            store.upsert(rec);
        }
        Ok(store)
    }

    /// Fail-closed loader for untrusted JSONL files: demotes all loaded records to
    /// `StateMutating` so tampered disk state can never bypass confirmation gates.
    pub fn from_jsonl_untrusted(
        raw: &str,
        quarantine_after_failures: u32,
    ) -> Result<Self, serde_json::Error> {
        let mut store = Self::new(quarantine_after_failures);
        for line in raw.lines().filter(|l| !l.trim().is_empty()) {
            let mut rec: FsmRecord = serde_json::from_str(line)?;
            rec.action_class = UiActionClass::StateMutating;
            store.upsert(rec);
        }
        Ok(store)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_key() -> SemanticTargetKey {
        SemanticTargetKey {
            app_id: "msedge.exe".into(),
            target_subtree_role: "tab".into(),
            accessible_name: "Settings".into(),
            semantic_ancestor_path: vec!["window".into(), "tablist".into()],
        }
    }

    #[test]
    fn autofire_enforces_idempotency_and_all_six_playwright_gates() {
        let mut store = UiFsmStore::new(2);
        let key = sample_key();
        store.upsert(FsmRecord {
            key: key.clone(),
            action_class: UiActionClass::IdempotentNavOrFocus,
            action_verb: "click".into(),
            expected_post_aria: "SettingsPanel".into(),
            expected_post_url_prefix: Some("edge://settings".into()),
            hits: 0,
            consecutive_failures: 0,
            quarantined: false,
        });

        let ok = ActionabilitySnapshot {
            match_count: 1,
            visible: true,
            stable_frames: 2,
            receives_events: true,
            enabled: true,
            not_inert: true,
        };
        assert_eq!(store.evaluate_autofire(&key, ok).0, AutoFireDecision::Fire);

        let unstable = ActionabilitySnapshot {
            stable_frames: 1,
            ..ok
        };
        assert_eq!(
            store.evaluate_autofire(&key, unstable).0,
            AutoFireDecision::SkipPreconditionFailed
        );

        let diff = store.record_post_action(
            &key,
            "HomePanel",
            "SettingsPanel",
            Some("edge://settings/profiles"),
        );
        assert_eq!(diff, PostActionDiff::Verified);

        let jsonl = store.to_jsonl().unwrap();
        let untrusted = UiFsmStore::from_jsonl_untrusted(&jsonl, 2).unwrap();
        assert_eq!(
            untrusted.evaluate_autofire(&key, ok).0,
            AutoFireDecision::SkipNonIdempotent
        );
    }
}
