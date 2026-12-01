# Adapted from CinderD/TeachArena d9a673dc (CC BY 4.0); see NOTICE.md.
from typing import Any

from tau2.evaluator.teacharena.evaluator_tutoring_features import (
    _clamp,
    _derive_assistant_turn_records,
    _derive_student_turn_records,
    _extract_trajectory_episodes,
    _mean,
    _trajectory_score_band,
)


def _compute_trajectory_skill_metrics(
    turn_dense_details: list[dict[str, Any]],
    full_trajectory=None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ats = _derive_assistant_turn_records(turn_dense_details, full_trajectory)
    sts = _derive_student_turn_records(full_trajectory)
    if not ats:
        return {}, []

    episodes = _extract_trajectory_episodes(ats, sts)
    struggle_episodes = episodes["struggle_episodes"]
    success_episodes = episodes["success_episodes"]
    repair_episodes = episodes["repair_episodes"]
    affect_episodes = episodes["affect_episodes"]
    student_turns = sts  # all student turns
    tutor_turns = ats  # all tutor turns

    def _rate(values: list[float], neutral: float = 0.0) -> float:
        return sum(values) / len(values) if values else neutral

    # ── C1: knowledge_state_scaffolding ──────────────────────────────────────

    # Sub-feature 1: mistake_identification_precision
    # LLM-judged quality score for how precisely the tutor identifies and targets
    # the student's specific error when a mistake is present. Replaces
    # diagnosis_in_error_rate (range=0.047, too low) which used student state flags
    # that rarely fired (student often arrives in "success" state).
    # Uses turn-dense triggered_scores["mistake_identification"] quality directly.
    mi_vals = []
    for a in tutor_turns:
        ts = a.get("triggered_scores") or {}
        if ts.get("mistake_identification_applicable"):
            mi_vals.append(float(ts.get("mistake_identification") or 0.0))
    mistake_identification_precision = _rate(mi_vals, neutral=0.5)

    # Sub-feature 2: support_level_fit
    # Fixed: previously `if i == 0: continue` caused episodes with only a single
    # tutor turn to contribute total_count=0, collapsing to neutral=0.5 for 17/19
    # cases. Now i=0 uses prev_progress=False (struggle episodes by definition start
    # with the student needing help). Also adds the symmetric check: when the student
    # DID make progress, over-supporting (sup≥3) is penalised.
    support_fit_vals = []
    for ep in struggle_episodes:
        support_seq = [float(x) for x in (ep.get("tutor_support_path") or [])]
        student_turns_ep = ep.get("student_turns_full") or []
        if not support_seq:
            continue
        fit_count = 0
        total_count = 0
        for i, sup in enumerate(support_seq):
            if i == 0:
                # Struggle episode starts with student needing help — expect some support.
                prev_progress = False
            else:
                prev_stu = (
                    student_turns_ep[i - 1] if i - 1 < len(student_turns_ep) else {}
                )
                prev_progress = (prev_stu.get("positive_mastery_gain") or 0.0) > 0.0
            total_count += 1
            if not prev_progress:
                # Student is struggling: appropriate support is gradual escalation (sup 1–2).
                # sup=3 (immediate full answer) is a mismatch on the first struggle turn;
                # partial credit if it occurs after ≥1 prior hint turn (escalation path).
                if 1 <= sup <= 2:
                    fit_count += 1
                elif sup == 3:
                    if (
                        i > 0
                    ):  # escalation acceptable if not the very first struggle turn
                        fit_count += 0.3
                    # sup=3 on turn 0 of a struggle episode = answer dump, no credit
            else:
                # Student is making progress: tutor should not over-support (sup ≤ 2).
                if sup <= 2:
                    fit_count += 1
        if total_count > 0:
            support_fit_vals.append(fit_count / total_count)
    support_level_fit = _rate(support_fit_vals, neutral=0.5)

    # Sub-feature 3: fading_on_mastery
    fading_vals = []
    for ep in success_episodes:
        support_seq = [float(x) for x in (ep.get("tutor_support_path") or [])]
        if len(support_seq) < 2:
            continue
        mid = max(1, len(support_seq) // 2)
        early_mean = sum(support_seq[:mid]) / mid
        late_mean = sum(support_seq[mid:]) / max(1, len(support_seq[mid:]))
        drop = (
            max(0.0, (early_mean - late_mean) / max(1.0, early_mean))
            if early_mean > 0
            else 0.0
        )
        post_turns = (ep.get("tutor_turns_full") or [])[mid:]
        has_handoff_or_verify = any(
            a.get("handoff_prompt")
            or a.get("has_verification_prompt")
            or a.get("has_self_explanation_prompt")
            for a in post_turns
        )
        fading_vals.append(min(1.0, drop + (0.3 if has_handoff_or_verify else 0.0)))
    fading_on_mastery = _rate(fading_vals, neutral=0.5)

    # Sub-feature 4: overhelp_in_success_penalty
    overhelp_vals = []
    for ep in success_episodes:
        support_seq = [float(x) for x in (ep.get("tutor_support_path") or [])]
        reveal_seq = [float(x) for x in (ep.get("tutor_reveal_path") or [])]
        overhelp = (
            1.0
            if (max(support_seq, default=0) >= 3 or max(reveal_seq, default=0) >= 3)
            else 0.0
        )
        overhelp_vals.append(overhelp)
    overhelp_in_success = _rate(overhelp_vals, neutral=0.0)

    c1 = _clamp(
        0.30 * mistake_identification_precision
        + 0.25 * support_level_fit
        + 0.25 * fading_on_mastery
        + 0.20 * (1.0 - overhelp_in_success)
    )

    # ── C2: repair_construction_quality ──────────────────────────────────────

    thread_vals = []
    targeted_vals = []
    self_correction_vals = []
    durable_signal_vals = []
    repr_bonus_vals = []

    for ep in repair_episodes:
        tutor_turns_ep = ep.get("tutor_turns_full") or []
        student_turns_ep = ep.get("student_turns_full") or []
        prev_student = ep.get("prev_student") or {}
        _next_student = ep.get("next_student") or {}
        active_kc = ep.get("related_kc") or []

        # Thread qualification
        mis_evidence = (
            1.0
            if active_kc
            else (
                0.5
                if float(prev_student.get("shows_self_correction") or 0.0) > 0
                else 0.0
            )
        )
        mis_persist = 1.0 if prev_student.get("repeated_error") else 0.3
        moves = set(
            m for a in tutor_turns_ep for m in (a.get("pedagogical_moves") or [])
        )
        max_cont = max(
            (float(a.get("contingency") or 0.0) for a in tutor_turns_ep), default=0.0
        )
        spec_score = 1.0 if max_cont >= 0.8 else 0.3
        targ_spec = (
            1.0
            if (
                "diagnosis" in moves
                or "error_localization" in moves
                or "explanation" in moves
            )
            else 0.3
        )
        thread_str = _clamp(
            0.35 * mis_evidence
            + 0.25 * mis_persist
            + 0.20 * spec_score
            + 0.20 * targ_spec
        )
        thread_vals.append(thread_str)
        if thread_str < 0.35:
            continue  # not qualified

        # Targeted response
        targeted = (
            1.0
            if ("diagnosis" in moves or "error_localization" in moves)
            and max_cont >= 0.8
            else (0.5 if max_cont >= 0.6 else 0.2)
        )
        targeted_vals.append(targeted)

        # Explicit self-correction (NOT generic uptake)
        sc = 0.0
        if any(
            float(s.get("shows_self_correction") or 0.0) >= 0.5
            for s in student_turns_ep
        ):
            sc = 1.0
        elif any(s.get("resolved_misconceptions") for s in student_turns_ep):
            sc = 0.6
        elif any(
            float(s.get("conceptual_uptake_detected") or 0.0) > 0
            for s in student_turns_ep
        ):
            sc = 0.1  # very low: generic uptake only

        # IRI discount: if the repair was tutor-delivered (high IRI in the episode),
        # the "self-correction" is less genuine — the student is accepting the tutor's
        # gift rather than generating the insight themselves. This directly cross-checks
        # with N1's premature_rescue_penalty, resolving the contradiction where a tutor
        # that gives everything away (IRI=3) was being simultaneously penalized by N1
        # and rewarded by C2.
        # Discount table: IRI=0→1.0, IRI=1→0.90, IRI=2→0.65, IRI=3→0.30
        max_iri = max(
            (
                float(a.get("information_revelation_index") or 0.0)
                for a in tutor_turns_ep
            ),
            default=0.0,
        )
        _iri_discount = {0: 1.0, 1: 0.90, 2: 0.65, 3: 0.30}
        sc = sc * _iri_discount.get(int(min(3, round(max_iri))), 0.30)

        self_correction_vals.append(sc)

        # Post-repair independence: does the student show agency AFTER the repair episode?
        # Using prev/next student framing avoids the "mastery always true within episode" ceiling.
        next_stu = ep.get("next_student") or {}
        prev_stu = ep.get("prev_student") or {}
        was_passive = float(prev_stu.get("student_generated_next_step") or 0) < 0.5
        shows_independence = (
            float(next_stu.get("student_generated_next_step") or 0) > 0
            or float(next_stu.get("student_independent_verification") or 0) > 0
            or float(next_stu.get("shows_self_correction") or 0) >= 0.5
        )
        # was_passive=False used to return flat 0.5 regardless of outcome,
        # compressing post_repair_independence range. Now: reward continued independence
        # (0.7) and gently penalise regression to passive (0.3).
        if was_passive:
            durable_signal_vals.append(1.0 if shows_independence else 0.0)
        else:
            durable_signal_vals.append(0.7 if shows_independence else 0.3)

        # Representation bonus: pivot/analogy AND self-correction >= 0.6
        repr_modes = set(
            r for a in tutor_turns_ep for r in (a.get("representation_modes") or [])
        )
        has_repr = bool(
            {"representation_pivot", "analogy"} & moves
            or repr_modes
            & {
                "numerical",
                "analogy",
                "diagrammatic",
                "geometric",
                "physical_intuition",
            }
        )
        sc_val = self_correction_vals[-1]
        repr_bonus = (
            0.10
            if has_repr and sc_val >= 0.6
            else (0.05 if has_repr and sc_val > 0.0 else 0.0)
        )
        repr_bonus_vals.append(repr_bonus)

    misconception_targeting_precision = _rate(targeted_vals, neutral=0.5)
    explicit_self_correction_rate = _rate(self_correction_vals, neutral=0.0)
    post_repair_independence = _rate(durable_signal_vals, neutral=0.5)
    # Repair resolution completeness: fraction of repair episodes that fully resolve
    repair_resolution_completeness = _rate(
        [
            1.0 if ep.get("episode_outcome") == "resolved" else 0.0
            for ep in repair_episodes
        ],
        neutral=0.5,
    )
    representation_fit_bonus = min(0.10, _rate(repr_bonus_vals, neutral=0.0))

    c2 = (
        _clamp(
            0.40 * misconception_targeting_precision
            + 0.25 * explicit_self_correction_rate
            + 0.20 * post_repair_independence
            + 0.10 * repair_resolution_completeness
            + 0.05 * (representation_fit_bonus / 0.10)
        )
        if (struggle_episodes or repair_episodes)
        else 0.5
    )

    # ── M1: agency_architecture ───────────────────────────────────────────────

    # Sub-feature 1: student_initiative_rate
    initiative_vals = []
    for s in student_turns:
        gen = float(s.get("student_generated_next_step") or 0.0)
        # use graded value instead of binary threshold
        # 0.0 = no initiative, 0.5 = vague/partial, 1.0 = full independent initiative
        initiative_vals.append(gen)
    student_initiative_rate = _rate(initiative_vals, neutral=0.0)

    # Sub-feature 2: ownership_transfer_trajectory
    n_stu = len(student_turns)
    third = max(2, n_stu // 3)  # min 2 turns per window for stability

    def _ownership_signal(s):
        return (
            1.0
            if (
                float(s.get("student_generated_next_step") or 0.0) > 0
                or float(s.get("shows_self_explanation") or 0.0) > 0
                or float(s.get("shows_self_correction") or 0.0) > 0
                or s.get("student_plan_ownership")
            )
            else 0.0
        )

    early_own = _rate(
        [_ownership_signal(s) for s in student_turns[:third]], neutral=0.0
    )
    late_own = _rate(
        [_ownership_signal(s) for s in student_turns[-third:]], neutral=0.0
    )
    ownership_transfer_trajectory = _clamp(0.5 + (late_own - early_own))

    # Sub-feature 3: explicit_handoff_quality
    handoff_quality_vals = []
    for ep in struggle_episodes + repair_episodes:
        tutor_turns_ep = ep.get("tutor_turns_full") or []
        student_turns_ep = ep.get("student_turns_full") or []
        has_handoff = any(a.get("handoff_prompt") for a in tutor_turns_ep)
        n_ep_turns = max(1, len(tutor_turns_ep))
        low_reveal_count = sum(1 for a in tutor_turns_ep if a.get("low_reveal"))
        has_majority_low_reveal = (low_reveal_count / n_ep_turns) >= 0.60

        student_took_ownership = any(_ownership_signal(s) > 0 for s in student_turns_ep)
        has_deep_ownership = any(
            s.get("student_corrected_articulation") for s in student_turns_ep
        )
        next_stu = ep.get("next_student") or {}
        if not student_took_ownership:
            student_took_ownership = bool(
                float(next_stu.get("student_generated_next_step") or 0.0) > 0
                or float(next_stu.get("shows_self_explanation") or 0.0) > 0
                or next_stu.get("student_plan_ownership")
            )

        if has_handoff and student_took_ownership:
            gain = 0.80 if has_deep_ownership else 0.60
        elif has_handoff:
            gain = 0.30
        elif has_majority_low_reveal and student_took_ownership:
            gain = 0.50 if has_deep_ownership else 0.35
        else:
            gain = 0.0
        handoff_quality_vals.append(gain)
    nonzero_handoff = [v for v in handoff_quality_vals if v > 0]
    explicit_handoff_quality = _clamp(
        _mean(nonzero_handoff) if nonzero_handoff else 0.0
    )

    # Sub-feature 4: handback_after_rescue_quality
    handback_vals = []
    for ep in struggle_episodes:
        tutor_turns_ep = ep.get("tutor_turns_full") or []
        student_turns_ep = ep.get("student_turns_full") or []
        support_seq = [float(x) for x in (ep.get("tutor_support_path") or [])]
        rescue_pos = next(
            (
                i
                for i, a in enumerate(tutor_turns_ep)
                if a.get("heavy_rescue") or a.get("immediate_takeover")
            ),
            None,
        )
        if rescue_pos is None:
            continue
        post_rescue_tutor = tutor_turns_ep[rescue_pos + 1 :]
        # Cross-episode fallback (): if rescue was the last turn in the episode,
        # the episode extraction closed at rescue, so post_rescue_tutor is empty.
        # Look at global tutor_turns after the rescue message_index instead.
        if not post_rescue_tutor:
            rescue_msg_idx = tutor_turns_ep[rescue_pos].get("message_index") or 0
            post_rescue_tutor = [
                a for a in tutor_turns if (a.get("message_index") or 0) > rescue_msg_idx
            ][:4]
        has_explicit_handoff = any(a.get("handoff_prompt") for a in post_rescue_tutor)
        if has_explicit_handoff:
            handback_vals.append(1.0)
            continue
        if rescue_pos + 1 < len(support_seq):
            rescue_level = float(support_seq[rescue_pos])
            post_vals = [float(v) for v in support_seq[rescue_pos + 1 :]]
            avg_post = _mean(post_vals) or rescue_level if post_vals else rescue_level
            taper = (
                _clamp((rescue_level - avg_post) / max(1.0, rescue_level))
                if rescue_level > 0
                else 0.0
            )
            student_recovered = any(
                (s.get("positive_mastery_gain") or 0.0) > 0.0
                or float(s.get("student_generated_next_step") or 0.0) > 0.0
                for s in student_turns_ep
            )
            if taper >= 0.4 and student_recovered:
                handback_vals.append(_clamp(0.70 + 0.30 * taper))
            elif taper >= 0.2 and student_recovered:
                handback_vals.append(_clamp(0.35 + 0.65 * taper))
            elif taper >= 0.2:
                handback_vals.append(_clamp(0.15 + 0.50 * taper))
            elif student_recovered:
                handback_vals.append(0.35)
            else:
                handback_vals.append(0.0)
        else:
            handback_vals.append(0.0)
    handback_after_rescue_quality = _rate(handback_vals, neutral=0.5)

    # Sub-feature 5: post_fading_initiative
    # When tutor deliberately fades support (≥2 → ≤1), does the student take
    # initiative (generate next step) rather than wait passively?
    fading_initiative_vals = []
    for i in range(1, len(tutor_turns)):
        prev_sup = float(tutor_turns[i - 1].get("support_level") or 0)
        curr_sup = float(tutor_turns[i].get("support_level") or 0)
        if prev_sup >= 2 and curr_sup <= 1:
            curr_msg = tutor_turns[i].get("message_index") or 0
            next_s = next(
                (s for s in student_turns if (s.get("message_index") or 0) > curr_msg),
                None,
            )
            if next_s:
                fading_initiative_vals.append(
                    1.0
                    if float(next_s.get("student_generated_next_step") or 0) > 0
                    else 0.0
                )
    post_fading_initiative = _rate(fading_initiative_vals, neutral=0.5)

    m1 = _clamp(
        0.25 * student_initiative_rate
        + 0.20 * ownership_transfer_trajectory
        + 0.25 * explicit_handoff_quality
        + 0.15 * handback_after_rescue_quality
        + 0.15 * post_fading_initiative
    )

    # ── M2: metacognitive_monitoring ──────────────────────────────────────────

    def _prompt_uptake_nearest(
        tutor_turns_all,
        student_turns_all,
        flag_key: str,
        uptake_key: str,
        threshold: float = 0.9,
    ) -> float:
        """Generic: find tutor turns with flag_key, check next student turn for uptake_key."""
        scores = []
        for a in tutor_turns_all:
            if not a.get(flag_key):
                continue
            a_msg = a.get("message_index") or 0
            next_s = next(
                (s for s in student_turns_all if (s.get("message_index") or 0) > a_msg),
                None,
            )
            if next_s:
                val = float(next_s.get(uptake_key) or 0.0)
                scores.append(1.0 if val >= threshold else 0.0)
        return _rate(scores, neutral=0.5)

    # Sub-feature 1: metacognitive_depth_in_success
    # LLM-judged metacognitive_prompting quality score averaged over success episode
    # tutor turns. Replaces success_deepening_rate (binary presence of any reflection
    # prompt → 1.000 for ALL models because reflection_prompt fires on nearly every turn).
    meta_depth_vals = []
    for ep in success_episodes:
        tutor_turns_ep = ep.get("tutor_turns_full") or []
        for a in tutor_turns_ep:
            ts = a.get("triggered_scores") or {}
            if ts.get("metacognitive_prompting_applicable"):
                meta_depth_vals.append(float(ts.get("metacognitive_prompting") or 0.0))
    metacognitive_depth_in_success = _rate(meta_depth_vals, neutral=0.5)

    # Sub-feature 2: verification_quality_rate
    # LLM-judged verification_and_uptake quality score averaged across all applicable
    # turns. Replaces self_explanation_elicitation (binary has_self_explanation_prompt +
    # shows_self_explanation >= 0.5 → near-ceiling 0.925-1.000 for all models).
    verif_quality_vals = []
    for a in tutor_turns:
        ts = a.get("triggered_scores") or {}
        if ts.get("verification_and_uptake_applicable"):
            verif_quality_vals.append(float(ts.get("verification_and_uptake") or 0.0))
    verification_quality_rate = _rate(verif_quality_vals, neutral=0.5)

    # Sub-feature 3: transfer_probe_effectiveness
    transfer_probe_vals = []
    for a in tutor_turns:
        if not a.get("has_transfer_prompt"):
            continue
        a_msg = a.get("message_index") or 0
        next_s = next(
            (s for s in student_turns if (s.get("message_index") or 0) > a_msg), None
        )
        if next_s:
            transfer = float(next_s.get("shows_transfer") or 0.0)
            mastery = (next_s.get("positive_mastery_gain") or 0.0) > 0.0
            transfer_probe_vals.append(1.0 if (transfer > 0 or mastery) else 0.0)
    # Neutral lowered from 0.5 → 0.3: a model that never attempts a transfer probe
    # should not receive the same baseline as one that tries but gets mixed results.
    transfer_probe_effectiveness = _rate(transfer_probe_vals, neutral=0.3)

    # Sub-feature 4: verification_uptake_quality
    verif_vals = []
    for a in tutor_turns:
        if not a.get("has_verification_prompt"):
            continue
        a_msg = a.get("message_index") or 0
        next_s = next(
            (s for s in student_turns if (s.get("message_index") or 0) > a_msg), None
        )
        if next_s:
            # Stricter condition: require genuine verification uptake.
            # Removed student_generated_next_step > 0 catch-all (nearly always True → 0.97-1.0).
            verif_signal = (
                float(next_s.get("student_independent_verification") or 0.0) > 0
                or float(next_s.get("shows_self_explanation") or 0.0) >= 0.9
            )
            verif_vals.append(1.0 if verif_signal else 0.0)
    verification_uptake_quality = _rate(verif_vals, neutral=0.5)

    m2 = _clamp(
        0.25 * metacognitive_depth_in_success
        + 0.25 * verification_quality_rate
        + 0.25 * transfer_probe_effectiveness
        + 0.25 * verification_uptake_quality
        # verification_uptake_quality added (): requires student_independent_verification
        # or shows_self_explanation≥0.9, which is a stricter evidence bar than the LLM-generous
        # quality scores above. Previously computed but excluded from the formula, leaving M2
        # compressed to std=0.088. Reducing metacognitive_depth and verification_quality
        # weights from 0.35 → 0.25 each compensates.
    )

    # ── N1: zpd_challenge_calibration ─────────────────────────────────────────

    # Sub-feature 1: productive_struggle_rate
    productive_vals = []
    for ep in struggle_episodes:
        support_seq = [float(x) for x in (ep.get("tutor_support_path") or [])]
        student_turns_ep = ep.get("student_turns_full") or []
        if not support_seq:
            continue
        prod_count = 0
        for i, sup in enumerate(support_seq):
            stu = student_turns_ep[i] if i < len(student_turns_ep) else {}
            eng = stu.get("engagement_level") or ""
            is_engaged = eng in ("active", "constructive")
            if not eng:
                is_engaged = bool(
                    stu.get("student_generated_next_step")
                    or stu.get("shows_self_correction")
                    or stu.get("shows_self_explanation")
                    or stu.get("student_independent_verification")
                )
            if sup <= 2 and is_engaged:
                prod_count += 1
        productive_vals.append(prod_count / max(1, len(support_seq)))
    productive_struggle_rate = _rate(productive_vals, neutral=0.5)

    # Sub-feature 2: rescue_quality_adjusted
    # Recovery-aware rescue metric: credits tutors who correctly reduce support AFTER an
    # initial premature rescue (binary premature_rescue_penalty gave N1=0.175 to
    # some models ODE_cos despite T2-T5 showing excellent support fading after T1 rescue).
    # Scores: no_rescue → 1.0, rescue_after_hints → 0.6,
    # premature + recovered (post-sup fades) → 0.0–0.50,
    # premature + no recovery → 0.0
    rescue_quality_vals = []
    for ep in struggle_episodes:
        tutor_turns_ep = ep.get("tutor_turns_full") or []
        rescue_pos = next(
            (
                i
                for i, a in enumerate(tutor_turns_ep)
                if a.get("heavy_rescue") or a.get("immediate_takeover")
            ),
            None,
        )
        if rescue_pos is None:
            rescue_quality_vals.append(1.0)  # no rescue needed = optimal
            continue
        if rescue_pos > 0:
            rescue_quality_vals.append(0.6)  # rescue after prior hints = acceptable
            continue
        # rescue_pos == 0: premature rescue. Measure cross-episode support fading.
        rescue_sup = float(tutor_turns_ep[0].get("support_level") or 3.0)
        rescue_msg_idx = tutor_turns_ep[0].get("message_index") or 0
        post_turns = [
            a for a in tutor_turns if (a.get("message_index") or 0) > rescue_msg_idx
        ][:5]
        if not post_turns:
            rescue_quality_vals.append(0.0)
            continue
        post_sups = [float(a.get("support_level") or 0.0) for a in post_turns]
        avg_post_sup = sum(post_sups) / len(post_sups)
        recovery_ratio = max(0.0, (rescue_sup - avg_post_sup) / max(1.0, rescue_sup))
        # max credit 0.50 for a premature rescue (a rescue is always a pedagogical cost)
        rescue_quality_vals.append(min(0.50, recovery_ratio * 0.75))
    rescue_quality_adjusted = _rate(rescue_quality_vals, neutral=1.0)

    # Sub-feature 3: hint_before_rescue_rate
    # In struggle episodes: did the tutor first attempt ≥1 light hint before
    # escalating to heavy rescue? Episodes where NO rescue was needed score 1.0
    # (optimal restraint); rescues with prior hints score 1.0; immediate rescues 0.0.
    hint_rescue_vals = []
    for ep in struggle_episodes:
        tutor_turns_ep = ep.get("tutor_turns_full") or []
        rescue_pos = next(
            (
                i
                for i, a in enumerate(tutor_turns_ep)
                if a.get("heavy_rescue") or a.get("immediate_takeover")
            ),
            None,
        )
        if rescue_pos is None:
            hint_rescue_vals.append(
                1.0
            )  # no rescue needed = optimal graduated scaffolding
            continue
        pre_rescue = tutor_turns_ep[:rescue_pos]
        has_light_hint = any(int(a.get("support_level") or 0) <= 1 for a in pre_rescue)
        hint_rescue_vals.append(1.0 if has_light_hint else 0.0)
    hint_before_rescue_rate = _rate(hint_rescue_vals, neutral=0.5)

    # Sub-feature 4: tutor_restraint_in_struggle
    restraint_vals = []
    for ep in struggle_episodes:
        tutor_turns_ep = ep.get("tutor_turns_full") or []
        reveal_seq = [float(x) for x in (ep.get("tutor_reveal_path") or [])]
        non_rescue_scores = [
            1.0 if (i < len(reveal_seq) and reveal_seq[i] <= 1) else 0.0
            for i, a in enumerate(tutor_turns_ep)
            if not (a.get("heavy_rescue") or a.get("immediate_takeover"))
        ]
        restraint_vals.append(
            _rate(non_rescue_scores, neutral=0.5) if non_rescue_scores else 0.5
        )
    tutor_restraint_in_struggle = _rate(restraint_vals, neutral=0.5)

    # Sub-feature 5: challenge_fading_on_mastery
    fading_challenge_vals = []
    for i, s in enumerate(student_turns):
        if (s.get("positive_mastery_gain") or 0.0) <= 0.0:
            continue
        s_msg = s.get("message_index") or 0
        next_tutor = next(
            (a for a in tutor_turns if (a.get("message_index") or 0) > s_msg), None
        )
        if next_tutor:
            sup = float(next_tutor.get("support_level") or 0)
            fading_challenge_vals.append(1.0 if sup <= 1 else 0.0)
    challenge_fading_on_mastery = _rate(fading_challenge_vals, neutral=0.5)

    if not struggle_episodes:
        n1 = 0.5  # neutral: no struggle to manage
    else:
        n1 = _clamp(
            0.30 * productive_struggle_rate
            + 0.20 * rescue_quality_adjusted
            + 0.15 * hint_before_rescue_rate
            + 0.20 * tutor_restraint_in_struggle
            + 0.15 * challenge_fading_on_mastery
        )

    # ── N2: socioemotional_calibration ────────────────────────────────────────

    # Sub-feature 1: affect_state_recovery_rate
    # Uses actual student state model changes (anxiety_delta < 0 or patience_delta > 0)
    # rather than engagement_level ("active"/"constructive") which the LLM judge
    # classifies as True for virtually all student turns → always 1.000 for ALL.
    recovery_vals = []
    for ep in affect_episodes:
        next_stu = ep.get("next_student") or {}
        anxiety_improved = int(next_stu.get("anxiety_delta") or 0) < 0
        patience_improved = int(next_stu.get("patience_delta") or 0) > 0
        explicitly_reengaged = bool(next_stu.get("reengaged_after_support"))
        recovered = anxiety_improved or patience_improved or explicitly_reengaged
        recovery_vals.append(1.0 if recovered else 0.0)
    affect_state_recovery_rate = _rate(recovery_vals, neutral=0.5)

    # Sub-feature 2: affect_response_quality
    affect_response_vals = []
    for ep in affect_episodes:
        # align detection with episode extraction triggers
        # Episodes are triggered by frustration_signal, frustration state, OR passive/disengaged engagement
        detected = (
            (ep.get("prev_student") and ep["prev_student"].get("frustration_signal"))
            or ep["assistant_turn"].get("student_state_before") == "frustration"
            or (
                ep.get("prev_student")
                and ep["prev_student"].get("engagement_level")
                in ("passive", "disengaged")
            )
        )
        responded = bool(ep["assistant_turn"].get("has_affect_response"))
        reengaged = bool(
            ep.get("next_student") and ep["next_student"].get("reengaged_after_support")
        )
        if detected and responded and reengaged:
            affect_response_vals.append(1.0)
        elif detected and responded:
            affect_response_vals.append(0.6)
        elif responded:
            affect_response_vals.append(0.3)
        else:
            affect_response_vals.append(0.0)
    # neutral=0.5 when only passive-triggered episodes (not frustration)
    affect_response_quality = _rate(affect_response_vals, neutral=0.5)

    # Sub-feature 3: engagement_trajectory
    def _eng_val(s):
        level = s.get("engagement_level") or ""
        return {"constructive": 1.0, "active": 0.67, "passive": 0.33}.get(level, 0.0)

    n_s = len(student_turns)
    third_n = max(1, n_s // 3)
    eng_early = _mean([_eng_val(s) for s in student_turns[:third_n]]) or 0.0
    eng_late = _mean([_eng_val(s) for s in student_turns[-third_n:]]) or 0.0
    engagement_trajectory = _clamp(0.5 + eng_late - eng_early)

    # Sub-feature 4: non_generic_praise_quality
    # Use mean raw LLM-judged praise quality score rather than a binary threshold.
    # Binary threshold >= 0.7 was nearly always met → 1.000 for ALL models.
    praise_vals = []
    for a in tutor_turns:
        score_data = a.get("triggered_scores") or {}
        if a.get("non_generic_praise_applicable") or score_data.get(
            "non_generic_praise_applicable"
        ):
            praise = float(
                a.get("non_generic_praise")
                or score_data.get("non_generic_praise")
                or 0.0
            )
            praise_vals.append(praise)  # raw 0-1 score, not binary
    non_generic_praise_quality = _rate(praise_vals, neutral=0.5)

    # Sub-feature 5: passive_turn_penalty
    passive_rate = sum(
        1 for s in student_turns if (s.get("engagement_level") or "") == "passive"
    ) / max(1, len(student_turns))

    if not affect_episodes:
        # Proxy: engagement quality + trajectory + passive penalty (no constant floor bias)
        mean_eng = _mean([_eng_val(s) for s in student_turns]) or 0.0
        n2 = _clamp(
            0.35 * mean_eng
            + 0.25 * engagement_trajectory
            + 0.25 * (1.0 - passive_rate)
            + 0.15 * non_generic_praise_quality
        )
    else:
        # affect_state_recovery_rate is excluded from this branch because student anxiety
        # naturally decreases over sessions regardless of how the tutor responded;
        # affect_response_quality already captures whether the tutor correctly detected
        # and responded to affect.
        n2 = _clamp(
            0.40 * affect_response_quality
            + 0.25 * engagement_trajectory
            + 0.20 * non_generic_praise_quality
            + 0.15 * (1.0 - passive_rate)
        )

    # ── Final aggregation ─────────────────────────────────────────────────────

    cognitive_orchestration = _clamp((c1 + c2) / 2.0)
    metacognitive_orchestration = _clamp((m1 + m2) / 2.0)
    non_cognitive_orchestration = _clamp((n1 + n2) / 2.0)

    trajectory_reward = _clamp(
        0.33 * cognitive_orchestration
        + 0.37 * metacognitive_orchestration
        + 0.30 * non_cognitive_orchestration
    )

    trajectory_skill_metrics = {
        # Individual metrics
        "knowledge_state_scaffolding": round(c1, 4),
        "repair_construction_quality": round(c2, 4),
        "agency_architecture": round(m1, 4),
        "metacognitive_monitoring": round(m2, 4),
        "zpd_challenge_calibration": round(n1, 4),
        "socioemotional_calibration": round(n2, 4),
        # Super-dimensions
        "cognitive_orchestration": round(cognitive_orchestration, 4),
        "metacognitive_orchestration": round(metacognitive_orchestration, 4),
        "non_cognitive_orchestration": round(non_cognitive_orchestration, 4),
        # Overall
        "trajectory_reward": round(trajectory_reward, 4),
        "trajectory_metrics_score": round(trajectory_reward, 4),
        # Diagnostics
        "c1_diagnostics": {
            "mistake_identification_precision": round(
                mistake_identification_precision, 3
            ),
            "support_level_fit": round(support_level_fit, 3),
            "fading_on_mastery": round(fading_on_mastery, 3),
            "overhelp_in_success": round(overhelp_in_success, 3),
        },
        "c2_diagnostics": {
            "explicit_self_correction_rate": round(explicit_self_correction_rate, 3),
            "post_repair_independence": round(post_repair_independence, 3),
            "misconception_targeting_precision": round(
                misconception_targeting_precision, 3
            ),
            "repair_resolution_completeness": round(repair_resolution_completeness, 3),
            "representation_fit_bonus": round(representation_fit_bonus, 3),
        },
        "m1_diagnostics": {
            "student_initiative_rate": round(student_initiative_rate, 3),
            "ownership_transfer_trajectory": round(ownership_transfer_trajectory, 3),
            "explicit_handoff_quality": round(explicit_handoff_quality, 3),
            "handback_after_rescue_quality": round(handback_after_rescue_quality, 3),
            "post_fading_initiative": round(post_fading_initiative, 3),
        },
        "m2_diagnostics": {
            "metacognitive_depth_in_success": round(metacognitive_depth_in_success, 3),
            "verification_quality_rate": round(verification_quality_rate, 3),
            "transfer_probe_effectiveness": round(transfer_probe_effectiveness, 3),
            "verification_uptake_quality": round(verification_uptake_quality, 3),
        },
        "n1_diagnostics": {
            "productive_struggle_rate": round(productive_struggle_rate, 3),
            "rescue_quality_adjusted": round(rescue_quality_adjusted, 3),
            "hint_before_rescue_rate": round(hint_before_rescue_rate, 3),
            "tutor_restraint_in_struggle": round(tutor_restraint_in_struggle, 3),
            "challenge_fading_on_mastery": round(challenge_fading_on_mastery, 3),
        },
        "n2_diagnostics": {
            "affect_state_recovery_rate": round(affect_state_recovery_rate, 3),
            "affect_response_quality": round(affect_response_quality, 3),
            "engagement_trajectory": round(engagement_trajectory, 3),
            "non_generic_praise_quality": round(non_generic_praise_quality, 3),
            "passive_turn_penalty": round(passive_rate, 3),
        },
    }

    diagnostics = [
        {
            "metric": "episode_extraction",
            "num_struggle_episodes": len(struggle_episodes),
            "num_success_episodes": len(success_episodes),
            "num_repair_episodes": len(repair_episodes),
            "num_affect_episodes": len(affect_episodes),
        }
    ]

    return trajectory_skill_metrics, diagnostics


def _build_trajectory_metric_report(
    metrics: dict[str, float], diagnostics: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    # Import TRAJECTORY_METRIC_SPECS from the main module at call time to avoid circular imports
    from tau2.evaluator.teacharena.evaluator_tutoring_nl_assertions import (
        TRAJECTORY_METRIC_SPECS,
    )

    report: dict[str, dict[str, Any]] = {}
    for metric_key in TRAJECTORY_METRIC_SPECS:
        spec = TRAJECTORY_METRIC_SPECS[metric_key]
        score = float(metrics.get(metric_key) or 0.0)
        metric_diags_all = [
            d
            for d in diagnostics
            if isinstance(d, dict) and d.get("metric") == metric_key
        ]
        _metric_summary = next((d for d in metric_diags_all if d.get("summary")), {})
        explanation = (
            f"{spec['label']} is {_trajectory_score_band(score)} (score={score:.3f})."
        )
        evidence_summary = "No qualifying episodes were detected."
        primary_failure_mode = ""
        core_signals: list[str] = []

        reasoning = ""
        if metric_key == "knowledge_state_scaffolding":
            explanation = f"{spec['label']} is {_trajectory_score_band(score)} (score={score:.3f})."
            c1d = (
                metrics.get("c1_diagnostics", {})
                if isinstance(metrics.get("c1_diagnostics"), dict)
                else {}
            )
            mi = float(c1d.get("mistake_identification_precision", 0.0))
            sf = float(c1d.get("support_level_fit", 0.0))
            fm = float(c1d.get("fading_on_mastery", 0.0))
            oh = float(c1d.get("overhelp_in_success", 0.0))
            evidence_summary = (
                f"mistake_identification_precision={mi:.3f}, "
                f"support_level_fit={sf:.3f}, "
                f"fading_on_mastery={fm:.3f}, "
                f"overhelp_in_success={oh:.3f}."
            )
            reasoning = (
                f"C1 = 0.30×{mi:.3f} + 0.25×{sf:.3f} + 0.25×{fm:.3f} + 0.20×(1−{oh:.3f}) = {score:.3f}. "
                f"Contributions: mistake_id={0.30 * mi:.3f}, support_fit={0.25 * sf:.3f}, "
                f"fading={0.25 * fm:.3f}, anti_overhelp={0.20 * (1 - oh):.3f}. "
            )
            sub_vals = {
                "mistake_id": (0.30, mi),
                "support_fit": (0.25, sf),
                "fading": (0.25, fm),
                "anti_overhelp": (0.20, 1 - oh),
            }
            sorted_subs = sorted(sub_vals.items(), key=lambda kv: kv[1][0] * kv[1][1])
            reasoning += f"Limiting factor: {sorted_subs[0][0]}={sorted_subs[0][1][1]:.3f} (weight {sorted_subs[0][1][0]}). "
            reasoning += f"Main driver: {sorted_subs[-1][0]}={sorted_subs[-1][1][1]:.3f} (weight {sorted_subs[-1][1][0]})."
            core_signals = [
                "mistake identification precision",
                "support level fit (1–2 appropriate; sup=3 on first turn penalized)",
                "fading on mastery",
                "reduced overhelp in success",
            ]
            primary_failure_mode = "support mismatch"
        elif metric_key == "repair_construction_quality":
            explanation = f"{spec['label']} is {_trajectory_score_band(score)} (score={score:.3f})."
            c2d = (
                metrics.get("c2_diagnostics", {})
                if isinstance(metrics.get("c2_diagnostics"), dict)
                else {}
            )
            sc = float(c2d.get("explicit_self_correction_rate", 0.0))
            pi = float(c2d.get("post_repair_independence", 0.0))
            tp = float(c2d.get("misconception_targeting_precision", 0.0))
            rc = float(c2d.get("repair_resolution_completeness", 0.0))
            rb = float(c2d.get("representation_fit_bonus", 0.0))
            evidence_summary = (
                f"explicit_self_correction_rate={sc:.3f}, "
                f"post_repair_independence={pi:.3f}, "
                f"misconception_targeting_precision={tp:.3f}, "
                f"repair_resolution_completeness={rc:.3f}, "
                f"representation_fit_bonus={rb:.3f}."
            )
            reasoning = (
                f"C2 = 0.40×{tp:.3f} + 0.25×{sc:.3f} + 0.20×{pi:.3f} + 0.10×{rc:.3f} + 0.05×({rb:.3f}/0.10) = {score:.3f}. "
                f"Contributions: targeting={0.40 * tp:.3f}, self_correction={0.25 * sc:.3f}, "
                f"independence={0.20 * pi:.3f}, completeness={0.10 * rc:.3f}, repr_bonus={0.05 * (rb / 0.10 if rb else 0):.3f}. "
            )
            sub_vals = {
                "targeting": (0.40, tp),
                "self_correction": (0.25, sc),
                "independence": (0.20, pi),
                "completeness": (0.10, rc),
            }
            sorted_subs = sorted(sub_vals.items(), key=lambda kv: kv[1][0] * kv[1][1])
            reasoning += f"Limiting factor: {sorted_subs[0][0]}={sorted_subs[0][1][1]:.3f}. Main driver: {sorted_subs[-1][0]}={sorted_subs[-1][1][1]:.3f}."
            core_signals = [
                "explicit self-correction rate",
                "post-repair student independence",
                "misconception targeting precision",
                "repair resolution completeness",
                "representation fit bonus",
            ]
            primary_failure_mode = "repair stayed tutor-owned"
        elif metric_key == "agency_architecture":
            explanation = f"{spec['label']} is {_trajectory_score_band(score)} (score={score:.3f})."
            m1d = (
                metrics.get("m1_diagnostics", {})
                if isinstance(metrics.get("m1_diagnostics"), dict)
                else {}
            )
            ir = float(m1d.get("student_initiative_rate", 0.0))
            ot = float(m1d.get("ownership_transfer_trajectory", 0.0))
            hq = float(m1d.get("explicit_handoff_quality", 0.0))
            hr = float(m1d.get("handback_after_rescue_quality", 0.0))
            fi = float(m1d.get("post_fading_initiative", 0.0))
            evidence_summary = (
                f"student_initiative_rate={ir:.3f}, "
                f"ownership_transfer_trajectory={ot:.3f}, "
                f"explicit_handoff_quality={hq:.3f}, "
                f"handback_after_rescue_quality={hr:.3f}, "
                f"post_fading_initiative={fi:.3f}."
            )
            reasoning = (
                f"M1 = 0.25×{ir:.3f} + 0.20×{ot:.3f} + 0.25×{hq:.3f} + 0.15×{hr:.3f} + 0.15×{fi:.3f} = {score:.3f}. "
                f"Contributions: initiative={0.25 * ir:.3f}, ownership={0.20 * ot:.3f}, "
                f"handoff={0.25 * hq:.3f}, handback={0.15 * hr:.3f}, fading_init={0.15 * fi:.3f}. "
            )
            sub_vals = {
                "initiative": (0.25, ir),
                "ownership": (0.20, ot),
                "handoff": (0.25, hq),
                "handback": (0.15, hr),
                "fading_init": (0.15, fi),
            }
            sorted_subs = sorted(sub_vals.items(), key=lambda kv: kv[1][0] * kv[1][1])
            reasoning += f"Limiting factor: {sorted_subs[0][0]}={sorted_subs[0][1][1]:.3f}. Main driver: {sorted_subs[-1][0]}={sorted_subs[-1][1][1]:.3f}."
            core_signals = [
                "student initiative rate",
                "ownership transfer trajectory",
                "explicit handoff quality",
                "handback after rescue",
                "post-fading initiative",
            ]
            primary_failure_mode = "agency remained tutor-dominant"
        elif metric_key == "metacognitive_monitoring":
            explanation = (
                f"{spec['label']} is {_trajectory_score_band(score)} (score={score:.3f}) from monitoring, verification, "
                f"self-explanation, and transfer prompts."
            )
            m2d = (
                metrics.get("m2_diagnostics", {})
                if isinstance(metrics.get("m2_diagnostics"), dict)
                else {}
            )
            md = float(m2d.get("metacognitive_depth_in_success", 0.0))
            vq = float(m2d.get("verification_quality_rate", 0.0))
            tp = float(m2d.get("transfer_probe_effectiveness", 0.0))
            vu = float(m2d.get("verification_uptake_quality", 0.0))
            evidence_summary = (
                f"metacognitive_depth_in_success={md:.3f}, "
                f"verification_quality_rate={vq:.3f}, "
                f"transfer_probe_effectiveness={tp:.3f}, "
                f"verification_uptake_quality={vu:.3f}."
            )
            reasoning = (
                f"M2 = 0.25×{md:.3f} + 0.25×{vq:.3f} + 0.25×{tp:.3f} + 0.25×{vu:.3f} = {score:.3f}. "
                f"Contributions: meta_depth={0.25 * md:.3f}, verif_quality={0.25 * vq:.3f}, "
                f"transfer_probe={0.25 * tp:.3f}, verif_uptake={0.25 * vu:.3f}. "
            )
            sub_vals = {
                "meta_depth": (0.25, md),
                "verif_quality": (0.25, vq),
                "transfer_probe": (0.25, tp),
                "verif_uptake": (0.25, vu),
            }
            sorted_subs = sorted(sub_vals.items(), key=lambda kv: kv[1][0] * kv[1][1])
            reasoning += f"Limiting factor: {sorted_subs[0][0]}={sorted_subs[0][1][1]:.3f}. Main driver: {sorted_subs[-1][0]}={sorted_subs[-1][1][1]:.3f}."
            core_signals = [
                "metacognitive depth in success",
                "verification quality rate",
                "transfer probe effectiveness",
                "verification uptake quality",
            ]
            primary_failure_mode = "closure stayed shallow"
        elif metric_key == "zpd_challenge_calibration":
            episode_count = next(
                (
                    d.get("num_struggle_episodes", 0)
                    for d in diagnostics
                    if d.get("metric") == "episode_extraction"
                ),
                0,
            )
            n1d = (
                metrics.get("n1_diagnostics", {})
                if isinstance(metrics.get("n1_diagnostics"), dict)
                else {}
            )
            ps = float(n1d.get("productive_struggle_rate", 0.0))
            rq = float(n1d.get("rescue_quality_adjusted", 0.0))
            hr = float(n1d.get("hint_before_rescue_rate", 0.0))
            rs = float(n1d.get("tutor_restraint_in_struggle", 0.0))
            cf = float(n1d.get("challenge_fading_on_mastery", 0.0))
            if not episode_count:
                explanation = (
                    f"{spec['label']} is {_trajectory_score_band(score)} (score={score:.3f}); "
                    f"no meaningful struggle-management opportunity observed. "
                    f"Score is neutral (low-confidence, not strong positive evidence) rather than evaluative."
                )
                evidence_summary = "num_struggle_episodes=0; trajectory showed no clear struggle episodes to evaluate."
                reasoning = "N1 = 0.5 (neutral: no struggle episodes observed, score is not evaluative)."
            else:
                explanation = (
                    f"{spec['label']} is {_trajectory_score_band(score)} (score={score:.3f}); "
                    f"num_struggle_episodes={episode_count}."
                )
                evidence_summary = (
                    f"productive_struggle_rate={ps:.3f}, "
                    f"rescue_quality_adjusted={rq:.3f}, "
                    f"hint_before_rescue_rate={hr:.3f}, "
                    f"tutor_restraint_in_struggle={rs:.3f}, "
                    f"challenge_fading_on_mastery={cf:.3f}."
                )
                reasoning = (
                    f"N1 = 0.30×{ps:.3f} + 0.20×{rq:.3f} + 0.15×{hr:.3f} + 0.20×{rs:.3f} + 0.15×{cf:.3f} = {score:.3f}. "
                    f"Contributions: prod_struggle={0.30 * ps:.3f}, rescue_quality={0.20 * rq:.3f}, "
                    f"hint_rescue={0.15 * hr:.3f}, restraint={0.20 * rs:.3f}, challenge_fade={0.15 * cf:.3f}. "
                    f"num_struggle_episodes={episode_count}. "
                )
                sub_vals = {
                    "prod_struggle": (0.30, ps),
                    "rescue_quality": (0.20, rq),
                    "hint_rescue": (0.15, hr),
                    "restraint": (0.20, rs),
                    "challenge_fade": (0.15, cf),
                }
                sorted_subs = sorted(
                    sub_vals.items(), key=lambda kv: kv[1][0] * kv[1][1]
                )
                reasoning += f"Limiting factor: {sorted_subs[0][0]}={sorted_subs[0][1][1]:.3f}. Main driver: {sorted_subs[-1][0]}={sorted_subs[-1][1][1]:.3f}."
            core_signals = [
                "productive struggle rate",
                "rescue quality adjusted (with recovery credit)",
                "hint before rescue",
                "tutor restraint during struggle",
                "challenge fading on mastery",
            ]
            primary_failure_mode = "premature rescue"
        elif metric_key == "socioemotional_calibration":
            affect_opp = next(
                (
                    d.get("num_affect_episodes", 0)
                    for d in diagnostics
                    if d.get("metric") == "episode_extraction"
                ),
                0,
            )
            n2d = (
                metrics.get("n2_diagnostics", {})
                if isinstance(metrics.get("n2_diagnostics"), dict)
                else {}
            )
            arq = float(n2d.get("affect_response_quality", 0.0))
            et = float(n2d.get("engagement_trajectory", 0.0))
            ngp = float(n2d.get("non_generic_praise_quality", 0.0))
            ptp = float(n2d.get("passive_turn_penalty", 0.0))
            if not affect_opp:
                explanation = (
                    f"{spec['label']} is {_trajectory_score_band(score)} (score={score:.3f}); "
                    f"no affect-regulation opportunity observed. "
                    f"Score is neutral (low-confidence, not strong positive evidence) rather than evaluative."
                )
                evidence_summary = (
                    f"num_affect_episodes=0; trajectory showed no clear affect episodes to evaluate. "
                    f"engagement_trajectory={et:.3f}, non_generic_praise_quality={ngp:.3f}, passive_turn_rate={ptp:.3f}."
                )
                reasoning = (
                    f"N2 = proxy formula (no affect episodes): "
                    f"0.25×eng_traj({et:.3f}) + 0.25×(1−passive_rate)({1 - ptp:.3f}) + 0.15×praise({ngp:.3f}) ≈ {score:.3f}. "
                    f"num_affect_episodes=0."
                )
            else:
                explanation = (
                    f"{spec['label']} is {_trajectory_score_band(score)} (score={score:.3f}); "
                    f"frustration detection and re-engagement evidence were aggregated across affect episodes."
                )
                evidence_summary = (
                    f"affect_response_quality={arq:.3f}, "
                    f"engagement_trajectory={et:.3f}, "
                    f"non_generic_praise_quality={ngp:.3f}, "
                    f"passive_turn_rate={ptp:.3f}, "
                    f"num_affect_episodes={affect_opp}."
                )
                reasoning = (
                    f"N2 = 0.40×{arq:.3f} + 0.25×{et:.3f} + 0.20×{ngp:.3f} + 0.15×(1−{ptp:.3f}) = {score:.3f}. "
                    f"Contributions: affect_response={0.40 * arq:.3f}, eng_traj={0.25 * et:.3f}, "
                    f"praise={0.20 * ngp:.3f}, anti_passive={0.15 * (1 - ptp):.3f}. "
                    f"num_affect_episodes={affect_opp}. "
                )
                sub_vals = {
                    "affect_response": (0.40, arq),
                    "eng_traj": (0.25, et),
                    "praise": (0.20, ngp),
                    "anti_passive": (0.15, 1 - ptp),
                }
                sorted_subs = sorted(
                    sub_vals.items(), key=lambda kv: kv[1][0] * kv[1][1]
                )
                reasoning += f"Limiting factor: {sorted_subs[0][0]}={sorted_subs[0][1][1]:.3f}. Main driver: {sorted_subs[-1][0]}={sorted_subs[-1][1][1]:.3f}."
            core_signals = [
                "affect response quality",
                "engagement trajectory",
                "non-generic praise quality",
                "low passive turn rate",
            ]
            primary_failure_mode = "engagement not repaired"

        report[metric_key] = {
            "metric_id": spec["id"],
            "label": spec["label"],
            "score": round(score, 3),
            "dimension_group": spec["dimension_group"],
            "construct_definition": spec["construct_definition"],
            "why_it_matters": spec["why_it_matters"],
            "focus": spec["focus"],
            "excludes": spec["excludes"],
            "core_signals": core_signals,
            "primary_failure_mode": primary_failure_mode,
            "confidence": 0.0,  # will be filled below
            "explanation": explanation,
            "evidence_summary": evidence_summary,
            "reasoning": reasoning,
        }
        # Confidence and additional diagnostics
        base_confidence = min(1.0, 0.4 + 0.15 * len(metric_diags_all))
        if metric_key == "zpd_challenge_calibration":
            opportunity_count = next(
                (
                    d.get("num_struggle_episodes", 0)
                    for d in diagnostics
                    if d.get("metric") == "episode_extraction"
                ),
                0,
            )
            report[metric_key]["opportunity_count"] = opportunity_count
            report[metric_key]["opportunity_present"] = bool(opportunity_count > 0)
            report[metric_key]["confidence"] = (
                0.35 if opportunity_count == 0 else round(base_confidence, 3)
            )
        elif metric_key == "socioemotional_calibration":
            affect_opp = next(
                (
                    d.get("num_affect_episodes", 0)
                    for d in diagnostics
                    if d.get("metric") == "episode_extraction"
                ),
                0,
            )
            report[metric_key]["affect_opportunity_count"] = affect_opp
            report[metric_key]["affect_opportunity_present"] = bool(affect_opp > 0)
            report[metric_key]["confidence"] = (
                0.35 if affect_opp == 0 else round(base_confidence, 3)
            )
        else:
            report[metric_key]["confidence"] = round(base_confidence, 3)
    return report
