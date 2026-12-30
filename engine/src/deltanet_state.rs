use crate::config::ModelConfig;

pub struct DeltaNetState {
    states: Vec<Vec<f32>>,
    conv_states: Vec<Vec<f32>>,
    num_deltanet_layers: usize,
    num_heads: usize,
    head_dim: usize,
    conv_len: usize,
    /// Session-identity generation (the #50 rung-3 GPU bridge's
    /// state-epoch key: pointer identity alone is ABA-fragile when the
    /// eval drops and re-allocates a session's state at the same
    /// address).
    pub generation: u64,
}

static DN_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl DeltaNetState {
    pub fn new(config: &ModelConfig) -> Self {
        let num_heads = config.deltanet_num_heads.unwrap_or(config.num_kv_heads);
        let head_dim = config.deltanet_head_dim.unwrap_or(config.head_dim);
        let num_deltanet_layers = config
            .layer_kinds
            .as_ref()
            .map(|kinds| {
                kinds
                    .iter()
                    .filter(|k| **k == crate::config::LayerKind::DeltaNet)
                    .count()
            })
            .unwrap_or(0);

        let state_size = num_heads * head_dim * head_dim;
        let states = (0..num_deltanet_layers)
            .map(|_| vec![0.0f32; state_size])
            .collect();
        let conv_states = (0..num_deltanet_layers).map(|_| Vec::new()).collect();

        Self {
            states,
            conv_states,
            num_deltanet_layers,
            num_heads,
            head_dim,
            conv_len: 0,
            generation: DN_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        }
    }

    /// Number of DeltaNet state slots (one per DeltaNet layer).
    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    pub fn state_mut(&mut self, deltanet_layer_idx: usize) -> &mut [f32] {
        debug_assert!(tempura_kernel_api::VerifiedDeltaNetState::well_formed(self));
        &mut self.states[deltanet_layer_idx]
    }

    pub fn state(&self, deltanet_layer_idx: usize) -> &[f32] {
        &self.states[deltanet_layer_idx]
    }

    pub fn conv_state(&self, deltanet_layer_idx: usize) -> &[f32] {
        &self.conv_states[deltanet_layer_idx]
    }

    pub fn conv_state_mut(&mut self, deltanet_layer_idx: usize) -> &mut [f32] {
        &mut self.conv_states[deltanet_layer_idx]
    }

    /// Grow (only) a lazily-empty conv-state slot to `needed` elements
    /// (the device GDN prefill arm can be the first to touch a fresh
    /// session's history; zero fill = "no history", the host path's
    /// `has_cs == false` semantics).
    pub fn ensure_conv_state_len(&mut self, deltanet_layer_idx: usize, needed: usize) {
        let buf = &mut self.conv_states[deltanet_layer_idx];
        if buf.len() < needed {
            debug_assert_eq!(buf.len(), 0, "conv state partially grown?");
            buf.resize(needed, 0.0);
            self.conv_len = self.conv_len.max(1);
        }
    }

    pub fn update_conv_state(
        &mut self,
        deltanet_layer_idx: usize,
        conv_dim: usize,
        kernel_size: usize,
        new_tokens: &[f32],
        seq_len: usize,
    ) {
        let history = kernel_size - 1;
        let needed = history * conv_dim;
        let buf = &mut self.conv_states[deltanet_layer_idx];
        if buf.len() != needed {
            buf.resize(needed, 0.0);
            self.conv_len = history;
        }
        if seq_len >= history {
            let start = (seq_len - history) * conv_dim;
            buf.copy_from_slice(&new_tokens[start..start + needed]);
        } else {
            let keep = (history - seq_len) * conv_dim;
            buf.copy_within(needed - keep..needed, 0);
            buf[keep..].copy_from_slice(&new_tokens[..seq_len * conv_dim]);
        }
    }

    pub fn reset(&mut self) {
        for s in &mut self.states {
            s.fill(0.0);
        }
        for c in &mut self.conv_states {
            c.fill(0.0);
        }
    }

    pub fn num_deltanet_layers(&self) -> usize {
        self.num_deltanet_layers
    }

    pub fn to_transfer(&self) -> DeltaNetStateTransfer {
        DeltaNetStateTransfer {
            states: self.states.clone(),
            // the conv histories are part of the resumable state: the
            // GDN conv1d reads them for the first (kernel-1) tokens of
            // any continued sequence (qwen4 decode resume, PD handoff).
            // They are NOT derivable from the recurrence states or the
            // KV cache, so the transfer must carry them.
            conv_states: self.conv_states.clone(),
            num_heads: self.num_heads,
            head_dim: self.head_dim,
        }
    }

    pub fn from_transfer(transfer: DeltaNetStateTransfer) -> Self {
        let num_deltanet_layers = transfer.states.len();
        let conv_states = if transfer.conv_states.len() == num_deltanet_layers {
            transfer.conv_states
        } else {
            // legacy shape (pre-conv-state transfers): empty histories —
            // the GDN conv re-warms from zeros
            (0..num_deltanet_layers).map(|_| Vec::new()).collect()
        };
        Self {
            states: transfer.states,
            conv_states,
            num_deltanet_layers,
            num_heads: transfer.num_heads,
            head_dim: transfer.head_dim,
            conv_len: 0,
            // a hydrated session is a NEW session (the wire-carried
            // generation died with the sender's struct)
            generation: DN_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        }
    }
}

impl tempura_kernel_api::VerifiedDeltaNetState for DeltaNetState {
    fn num_layers(&self) -> usize {
        self.num_deltanet_layers
    }
    fn num_heads(&self) -> usize {
        self.num_heads
    }
    fn head_dim(&self) -> usize {
        self.head_dim
    }
    fn state_size(&self) -> usize {
        self.num_heads * self.head_dim * self.head_dim
    }
    fn well_formed(&self) -> bool {
        self.states.len() == self.num_deltanet_layers
            && self.num_heads >= 1
            && self.head_dim >= 1
            && self
                .states
                .iter()
                .all(|s| s.len() == self.num_heads * self.head_dim * self.head_dim)
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DeltaNetStateTransfer {
    pub states: Vec<Vec<f32>>,
    /// Per-layer GDN conv1d histories (added for the PD transfer: the
    /// decode-side resume needs them; `#[serde(default)]` keeps the
    /// legacy JSON/serde shape decodable).
    #[serde(default)]
    pub conv_states: Vec<Vec<f32>>,
    pub num_heads: usize,
    pub head_dim: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::LayerKind;

    fn hybrid_test_config() -> ModelConfig {
        let mut cfg = ModelConfig::tiny_test();
        cfg.layer_kinds = Some(vec![
            LayerKind::DeltaNet,
            LayerKind::DeltaNet,
            LayerKind::DeltaNet,
            LayerKind::Attention,
        ]);
        cfg.num_layers = 4;
        cfg
    }

    #[test]
    fn test_deltanet_state_new() {
        let cfg = hybrid_test_config();
        let state = DeltaNetState::new(&cfg);
        assert_eq!(state.num_deltanet_layers(), 3);
        assert!(tempura_kernel_api::VerifiedDeltaNetState::well_formed(
            &state
        ));
    }

    #[test]
    fn test_deltanet_state_reset() {
        let cfg = hybrid_test_config();
        let mut state = DeltaNetState::new(&cfg);
        state.state_mut(0)[0] = 42.0;
        state.reset();
        assert_eq!(state.state(0)[0], 0.0);
    }

    #[test]
    fn test_deltanet_state_transfer_roundtrip() {
        let cfg = hybrid_test_config();
        let mut state = DeltaNetState::new(&cfg);
        #[allow(clippy::approx_constant)]
        let sentinel = 3.14f32;
        state.state_mut(1)[0] = sentinel;
        // conv history must survive the transfer too (the GDN conv1d
        // reads it on resumed sequences — the PD decode-side resume)
        state.update_conv_state(2, 6, 4, &[0.5; 6 * 4], 4);

        let transfer = state.to_transfer();
        let restored = DeltaNetState::from_transfer(transfer);
        assert_eq!(restored.state(1)[0], sentinel);
        assert_eq!(restored.num_deltanet_layers(), 3);
        assert_eq!(restored.conv_state(2).len(), 3 * 6);
        assert_eq!(restored.conv_state(2)[0], 0.5);
        assert!(tempura_kernel_api::VerifiedDeltaNetState::well_formed(
            &restored
        ));
    }
}
