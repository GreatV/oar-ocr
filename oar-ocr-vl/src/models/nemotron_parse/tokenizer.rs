use crate::Error;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::{
    AddedVocabulary, Decoder, Model, NormalizedString, Normalizer, NormalizerWrapper, Tokenizer,
};

pub(super) struct NemotronTokenizer {
    inner: Tokenizer,
    aliases: HashMap<u32, String>,
}

#[derive(Deserialize)]
struct TokenId {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
struct Checkpoint {
    #[serde(default)]
    added_tokens: Vec<TokenId>,
}

impl NemotronTokenizer {
    pub(super) fn from_bytes(bytes: &[u8]) -> tokenizers::Result<Self> {
        let direct = Tokenizer::from_bytes(bytes);
        let checkpoint: Checkpoint = serde_json::from_slice(bytes)?;
        let tokenizer = match direct {
            Ok(inner) => Self {
                inner,
                aliases: HashMap::new(),
            },
            Err(err) if err.to_string().contains("DuplicatePatternError") => {
                Self::from_normalized_aliases(bytes, &checkpoint.added_tokens)?
            }
            Err(err) => return Err(err),
        };

        if tokenizer.inner.get_decoder().is_none() {
            return Err("Nemotron Parse tokenizer has no decoder".into());
        }
        for TokenId { id, content } in checkpoint.added_tokens {
            if tokenizer.added_spelling(id) != Some(content.as_str()) {
                return Err(
                    format!("Nemotron Parse tokenizer expected {content:?} at ID {id}").into(),
                );
            }
        }
        Ok(tokenizer)
    }

    fn from_normalized_aliases(bytes: &[u8], entries: &[TokenId]) -> tokenizers::Result<Self> {
        // Load every entry in checkpoint order before filtering the matcher. This lets
        // tokenizers assign sequential new IDs and reuse IDs already in the BPE model.
        let mut json: serde_json::Value = serde_json::from_slice(bytes)?;
        let normalizer: NormalizerWrapper = serde_json::from_value(json["normalizer"].take())?;
        let mut inner: Tokenizer = serde_json::from_value(json)?;
        let added = inner.get_added_vocabulary();

        // Pin matcher IDs to the complete vocabulary. Keeping only the first entry for
        // each normalized spelling must not renumber later matches or change BPE itself.
        let ids = WordLevel::builder()
            .vocab(added.get_vocab().clone())
            .build()?;
        let mut seen = HashSet::new();
        let mut matches = Vec::new();
        let mut aliases = HashMap::new();
        for entry in entries {
            let id = ids
                .token_to_id(&entry.content)
                .ok_or_else(|| format!("missing added token {:?}", entry.content))?;
            let token = &added.get_added_tokens_decoder()[&id];
            if token.normalized {
                let mut pattern = NormalizedString::from(token.content.as_str());
                normalizer.normalize(&mut pattern)?;
                if !seen.insert(pattern.get().to_owned()) {
                    aliases.insert(id, token.content.clone());
                    continue;
                }
            }
            matches.push(token.clone());
        }

        let mut matcher = AddedVocabulary::new();
        matcher.add_tokens(matches, &ids, Some(&normalizer))?;
        inner
            .with_added_vocabulary(AddedVocabulary::new())
            .with_normalizer(Some(normalizer))?
            .with_added_vocabulary(matcher);
        Ok(Self { inner, aliases })
    }

    fn added_spelling(&self, id: u32) -> Option<&str> {
        self.aliases.get(&id).map(String::as_str).or_else(|| {
            self.inner
                .get_added_vocabulary()
                .get_added_tokens_decoder()
                .get(&id)
                .map(|t| t.content.as_str())
        })
    }

    pub(super) fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.inner
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|e| Error::config(e.to_string()))
    }

    pub(super) fn decode(&self, ids: &[u32]) -> Result<String, Error> {
        // Normalization is for input matching. The checkpoint decoder expects original
        // spellings even for non-aliases such as Thai sara am, which NFKC decomposes.
        let tokens = ids
            .iter()
            .filter_map(|&id| {
                self.added_spelling(id)
                    .map(str::to_owned)
                    .or_else(|| self.inner.get_model().id_to_token(id))
            })
            .collect();
        self.inner
            .get_decoder()
            .expect("checked at load")
            .decode(tokens)
            .map_err(|e| Error::config(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn checkpoint(entries: &[(u32, &str, bool)]) -> Vec<u8> {
        let tokens: Vec<_> = entries
            .iter()
            .map(|(id, content, normalized)| {
                json!({
                    "id": id, "content": content, "single_word": false, "lstrip": false,
                    "rstrip": false, "normalized": normalized, "special": !normalized
                })
            })
            .collect();
        serde_json::to_vec(&json!({
            "normalizer": {"type": "NFKC"},
            "model": {"type": "BPE", "vocab": {"a": 0, "ﬤ": 1}, "merges": []},
            "added_tokens": tokens,
            "decoder": {"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true}
        })).unwrap()
    }

    #[test]
    fn normalized_matches_keep_checkpoint_ids_and_original_decoder_spellings() {
        let tokenizer = NemotronTokenizer::from_bytes(&checkpoint(&[
            (2, "Ύ", true),
            (3, "ϓ", true),
            (4, "כ", true),
            (1, "ﬤ", true),
            (5, "ำ", true),
            (6, "<predict_bbox>", false),
        ]))
        .unwrap();
        assert_eq!(
            tokenizer.encode("aΎϓΥ\u{301}<predict_bbox>").unwrap(),
            [0, 2, 2, 2, 6]
        );
        assert_eq!(tokenizer.encode("כﬤำ").unwrap(), [4, 4, 5]);
        assert_eq!(
            tokenizer.decode(&[0, 1, 2, 3, 4, 5, 6]).unwrap(),
            "aﬤΎϓכำ<predict_bbox>"
        );
    }

    #[test]
    fn direct_load_preserves_thai_spelling() {
        let tokenizer = NemotronTokenizer::from_bytes(&checkpoint(&[(2, "ำ", true)])).unwrap();
        assert_eq!(tokenizer.encode("ำ").unwrap(), [2]);
        assert_eq!(tokenizer.decode(&[2]).unwrap(), "ำ");
    }

    #[test]
    fn rejects_inconsistent_checkpoint_ids() {
        for entries in [vec![(0, "ﬤ", true)], vec![(2, "Ύ", true), (7, "ϓ", true)]] {
            let error = NemotronTokenizer::from_bytes(&checkpoint(&entries))
                .err()
                .unwrap();
            assert!(error.to_string().contains("expected"), "{error}");
        }
    }
}
