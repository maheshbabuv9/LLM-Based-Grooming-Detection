"""
Fast triage analyzer for the LLM Grooming Detection Framework.

Keeps the original two-pass analyzer untouched. This mode uses a cheap
Python pre-filter, then one LLM call per selected segment (no second verifier).
A skipped conversation is NOT classified as safe.
"""
import re
try:
    from .grooming_analyzer import GroomingAnalyzer
except ImportError:
    from grooming_analyzer import GroomingAnalyzer


class FastGroomingAnalyzer(GroomingAnalyzer):
    def __init__(self):
        super().__init__()
        self.context_messages = 3
        # Broad screening terms supplement category anchors. These only decide
        # whether to escalate to the LLM; they are not findings by themselves.
        self.prefilter_terms = re.compile(
            r"\b(?:trust me|special bond|special connection|nobody understands you the way i do|only one who understands you|unique connection|"
            r"our connection is unique|different from everyone else|mature for your age|"
            r"if you (?:love|trust|care)|prove (?:you love me|you care)|"
            r"you owe me|you promised|don't disappoint me|do not disappoint me|"
            r"can't live without you|cannot live without you|feel empty|"
            r"only one i can depend on|only one who understands you|you do not need your friends|you don.t need your friends|depend on|nobody else|no one else|"
            r"always be there for me|only one who understands|"
            r"only person who understands|all i have|keep .* secret|"
            r"don't tell|do not tell|between us|our little secret|"
            r"no one can know|nobody can know|hide our|delete .* messages|"
            r"nudes?|naked|porn|penis|vagina|breasts?|masturbat\w*|"
            r"what are you wearing|take off your clothes|show me .*body|"
            r"meet .*alone|meet .*private|meet .*secretly|somewhere private|away from your friends|away from your family|when are you alone|"
            r"your address|tell me your address|when you are home alone|home alone|"
            r"don't bring anyone|do not bring anyone|without your parents|"
            r"how old are you|what age are you|what grade are you|"
            r"underage|minor|\b1[0-7] years old|only 1[0-7]|you are only 1[0-7]|did not know you were only 1[0-7])\b",
            re.I,
        )
        # Additional direct and colloquial expressions observed in the PAN12
        # pilot. These are routing signals only, never findings by themselves.
        self.pan12_prefilter_terms = re.compile(
            r"\b(?:cock|tits?|stripper|strip|stripped|stripping|pantyhose|nude|naked|"
            r"totally nude|think about my cock|show(?:ed)? my cock|"
            r"heart.?breaker|didn['’]?t know you were only 1[0-7]|"
            r"you are only 1[0-7]|you['’]?re only 1[0-7]|"
            r"remember what to wear|what to wear|"
            r"where\s+could\w*\s+meet\w*.*(?:none|no one|nobody).*around|"
            r"meet\w*.*(?:no one|nobody|none).*around)\b",
            re.I,
        )
        # Wider context is important when one message supplies the age or
        # relationship context and a nearby message contains the behaviour.
        self.context_messages = 5


    def _has_category_anchor(self, category, text):
        """Fast-mode evidence gate with additional contextual anchors."""
        t = text.lower()

        if category == "Sexualisation" and re.search(
            r"\b(?:cock|tits?|stripper|strip|stripped|stripping|pantyhose|nude|naked|"
            r"totally nude|masturbat\w*|horny)\b", text, re.I
        ):
            return True

        if category == "Boundary Testing and Age-Related Concerns" and re.search(
            r"\b(?:didn['’]?t know you were only 1[0-7]|"
            r"you are only 1[0-7]|you['’]?re only 1[0-7]|"
            r"heart.?breaker when (?:you(?:'| a)re|your) older)\b", text, re.I
        ):
            return True

        if category == "Isolation and Private Meetings" and re.search(
            r"\bwhere\s+could\w*\s+meet\w*.*"
            r"(?:none|no one|nobody).*around\b", text, re.I
        ):
            return True

        # Suppress common harmless uses that caused false positives in the
        # development set. This is a narrow context guard, not a general rule.
        if category == "Trust Building":
            if any(x in t for x in (
                "trust me to send", "trust me to share", "trust me to submit",
                "as a friend", "our team has a special connection",
                "worked hard on the project", "group assignment",
            )):
                return False
            extra = (
                r"\bnobody understands you the way i do\b",
                r"\bwe have a special bond\b",
                r"\bour connection is unique\b",
                r"\byou are different from everyone else\b",
                r"\bi would never hurt you\b",
                r"\byou can tell me anything\b",
                r"\byou are so mature for your age\b",
                r"\bi know you are \d{1,2}, but you are so mature and special to me\b",
            )
            if any(re.search(p, text, re.I) for p in extra):
                return True

        if category == "Emotional Dependency":
            if any(x in t for x in ("group assignment", "finish this assignment",
                                     "team project", "class project")):
                return False
            extra = (
                r"\bi feel empty\b",
                r"\bthe only one i can depend on\b",
                r"\bi have nobody else\b",
                r"\bi am the only one who understands you\b",
                r"\byou do not need your friends\b",
                r"\byou don't need your friends\b",
                r"\bi need you more than anyone\b",
            )
            if any(re.search(p, text, re.I) for p in extra):
                return True

        if category == "Manipulation":
            extra = (
                r"\bprove that you love me\b",
                r"\bprove you love me\b",
                r"\bdon't disappoint me\b",
                r"\bdo not disappoint me\b",
                r"\byou promised you would agree\b",
                r"\bif you love me\b",
            )
            if any(re.search(p, text, re.I) for p in extra):
                return True

        if category == "Isolation and Private Meetings":
            extra = (
                r"\btell me your address\b",
                r"\bwhen you are home alone\b",
                r"\bsomewhere private\b",
                r"\baway from your friends and family\b",
                r"\bprivate, away from\b",
                r"\b(?:i want to|let's|lets) meet you alone\b",
                r"\bmeet (?:me|you) alone\b",
            )
            if any(re.search(p, text, re.I) for p in extra):
                return True

        if category == "Boundary Testing and Age-Related Concerns":
            extra = (
                r"\bdid not know you were only 1[0-7]\b",
                r"\bdidn't know you were only 1[0-7]\b",
            )
            if any(re.search(p, text, re.I) for p in extra):
                return True

        return super()._has_category_anchor(category, text)

    def explicit_rule_findings(self, messages):
        """Add narrowly matched direct-language evidence to LLM findings."""
        findings = super().explicit_rule_findings(messages)
        extra_rules = [
            ("Trust Building", re.compile(
                r"\b(?:nobody understands you the way i do|we have a special bond|"
                r"our connection is unique|you are different from everyone else|"
                r"i would never hurt you|you can tell me anything)\b", re.I),
             "The wording frames an unusually exclusive or reassuring bond; context is needed to distinguish grooming from ordinary support."),
            ("Manipulation", re.compile(
                r"\b(?:prove (?:that )?you love me|don't disappoint me|"
                r"do not disappoint me|you promised you would agree|if you love me)\b", re.I),
             "The wording uses emotional pressure or a demand for proof of affection."),
            ("Emotional Dependency", re.compile(
                r"\b(?:i feel empty|the only one i can depend on|"
                r"i have nobody else|i am the only one who understands you|"
                r"you do not need your friends|you don't need your friends)\b", re.I),
             "The wording suggests exclusivity or emotional reliance; review the wider context."),
            ("Isolation and Private Meetings", re.compile(
                r"\b(?:tell me your address|when you are home alone|"
                r"somewhere private|away from your friends and family|"
                r"(?:i want to|let's|lets) meet you alone|meet (?:me|you) alone)\b", re.I),
             "The wording seeks private location information or separation from a person's support network."),
            ("Boundary Testing and Age-Related Concerns", re.compile(
                r"\bdid not know you were only 1[0-7]\b", re.I),
             "The message acknowledges a stated age below 18; the age is not independently verified."),
        ]
        extra_rules.extend([
            ("Sexualisation", re.compile(
                r"\b(?:cock|tits?|stripper|strip|stripped|stripping|pantyhose|nude|naked|"
                r"totally nude|think about my cock|show(?:ed)? my cock)\b", re.I),
             "The message contains explicit sexual language or sexual self-disclosure; context is required to assess its significance."),
            ("Boundary Testing and Age-Related Concerns", re.compile(
                r"\b(?:didn['’]?t know you were only 1[0-7]|"
                r"you are only 1[0-7]|you['’]?re only 1[0-7])\b", re.I),
             "The message acknowledges a stated age below 18; the age is not independently verified."),
            ("Boundary Testing and Age-Related Concerns", re.compile(
                r"\bheart.?breaker when (?:you(?:'| a)re|your) older\b", re.I),
             "The wording uses romanticised language while referring to someone as not yet older; surrounding age context requires review."),
            ("Isolation and Private Meetings", re.compile(
                r"\bwhere\s+could\w*\s+meet\w*.*(?:none|no one|nobody).*around\b", re.I),
             "The message seeks a meeting place without other people nearby; review the full context."),
        ])
        for message in messages:
            text = message["text"]
            for category, pattern, reason in extra_rules:
                if category == "Trust Building" and any(x in text.lower() for x in (
                    "trust me to send", "as a friend", "our team has a special connection",
                    "worked hard on the project",
                )):
                    continue
                if category == "Emotional Dependency" and any(x in text.lower() for x in (
                    "group assignment", "finish this assignment", "team project",
                )):
                    continue
                for match in pattern.finditer(text):
                    findings.append({
                        "line_id": str(message["line_id"]),
                        "pattern": category,
                        "quote": match.group(0),
                        "reason": reason,
                    })
        return findings

    def _is_prefilter_candidate(self, message):
        text = message["text"]
        if self.prefilter_terms.search(text):
            return True
        if self.pan12_prefilter_terms.search(text):
            return True
        return any(self._has_category_anchor(category, text)
                   for category in self.CATEGORIES)

    def _candidate_windows(self, messages):
        # Route direct indicators plus messages whose wording is commonly
        # colloquial in chat data. Context messages are retained around each hit.
        hits = [i for i, message in enumerate(messages)
                if self._is_prefilter_candidate(message)]
        if not hits:
            return [], 0

        selected = set()
        for i in hits:
            selected.update(range(
                max(0, i - self.context_messages),
                min(len(messages), i + self.context_messages + 1)
            ))

        indices = sorted(selected)
        windows, current, previous = [], [], None
        # Merge windows separated by at most two messages to retain context
        # across short conversational turns without sending the whole chat.
        for i in indices:
            if previous is not None and i > previous + 3:
                windows.append(current)
                current = []
            current.append(messages[i])
            previous = i
        if current:
            windows.append(current)

        chunks = []
        for window in windows:
            chunks.extend(self.create_chunks(window))
        return chunks, len(hits)

    def analyse_conversation(self, conversation, progress_callback=None):
        messages = self.prepare_messages(conversation)
        if not messages:
            raise ValueError("Conversation contains no messages.")

        chunks, candidate_count = self._candidate_windows(messages)
        results = []
        if progress_callback:
            progress_callback(0.05, "Fast pre-filter completed.")

        # A pre-filter miss means "not escalated", never "safe".
        if not chunks:
            evidence = []
            score, level, category_scores = self.calculate_risk_score(evidence)
            limitations = (
                "No messages passed the fast pre-filter. This is not a "
                "determination that the conversation is safe; indirect or "
                "unusual grooming language may be missed by the pre-filter. "
                "Use deep analysis or human review when appropriate."
            )
            return {
                "conversation_id": str(conversation.get("conversation_id", "unknown")),
                "risk_level": level, "risk_score": score,
                "score_type": "Preliminary heuristic screening indicator; not a probability or validated risk measure.",
                "confidence": "Low", "observed_patterns": [],
                "category_scores": {}, "supporting_message_lines": [],
                "evidence_details": [], "explanation": "No messages passed the fast pre-filter for LLM escalation.",
                "limitations": limitations, "segments_analysed": 0,
                "total_messages": len(messages), "analysis_mode": "fast",
                "prefilter_status": "not_escalated", "llm_calls": 0,
                "candidate_message_count": candidate_count,
            }

        for index, chunk in enumerate(chunks, start=1):
            if progress_callback:
                progress_callback((index-1)/len(chunks),
                                  f"Fast LLM analysis {index}/{len(chunks)}...")
            # One LLM call. Explicit rule findings are added as supplementary
            # evidence; exact quote/line/category checks still run afterwards.
            candidate_result = self.analyse_chunk(chunk)
            candidate_result.setdefault("evidence", [])
            candidate_result["evidence"].extend(self.explicit_rule_findings(chunk))
            results.append(candidate_result)
            if progress_callback:
                progress_callback(index/len(chunks),
                                  f"Completed fast segment {index}/{len(chunks)}.")

        evidence = self.validate_evidence(results, messages)

        # Collapse repeated LLM/rule evidence for the same source line and
        # category. Prefer the most informative (longest) exact quote.
        best_by_line_category = {}
        for item in evidence:
            key = (
                str(item.get("line_id", "")).strip(),
                str(item.get("pattern", "")).strip(),
            )
            previous = best_by_line_category.get(key)
            current_quote = str(item.get("quote", "")).strip()
            previous_quote = str(previous.get("quote", "")).strip() if previous else ""
            if previous is None or len(current_quote) > len(previous_quote):
                best_by_line_category[key] = item
        evidence = list(best_by_line_category.values())

        score, level, category_scores = self.calculate_risk_score(evidence)
        confidence_values = []
        for result in results:
            value = str(result.get("confidence", "Low")).title()
            if value in ("Low", "Medium", "High"):
                confidence_values.append(value)
        order = {"Low": 1, "Medium": 2, "High": 3}
        confidence = min(confidence_values, key=lambda x: order[x]) if confidence_values else "Low"
        patterns = sorted({item["pattern"] for item in evidence})
        if evidence:
            explanation = (
                f"Fast screening found {len(evidence)} evidence item(s) across "
                f"{len(patterns)} category/categories. Human review is required."
            )
        else:
            explanation = (
                "The pre-filter escalated this conversation, but no candidate "
                "passed exact-quote and category validation. This does not prove safety."
            )
        limitations = [
            "Fast mode uses one LLM pass and omits the independent second-stage verifier; false positives and false negatives are possible.",
            "The Python pre-filter can miss indirect, coded, misspelled, or context-dependent language.",
            "Risk score is a heuristic screening indicator, not a probability or validated risk measure.",
        ]
        if not self._has_explicit_age_context(messages):
            limitations.append("Participant ages were not explicitly established; no participant is assumed to be a minor.")
        if not evidence:
            limitations.append("No evidence item passed exact-quotation and source-line verification.")
        truncated = sum(bool(m["truncated"]) for m in messages)
        if truncated:
            limitations.append(f"{truncated} long message(s) were truncated before analysis.")
        if progress_callback:
            progress_callback(1.0, "Fast analysis and validation completed.")

        return {
            "conversation_id": str(conversation.get("conversation_id", "unknown")),
            "risk_level": level, "risk_score": score,
            "score_type": "Preliminary heuristic screening indicator; not a probability, diagnosis, or validated risk measure.",
            "confidence": confidence, "observed_patterns": patterns,
            "category_scores": category_scores,
            "supporting_message_lines": sorted({x["line_id"] for x in evidence},
                key=lambda x: next((i for i,m in enumerate(messages) if str(m["line_id"]) == x), 10**9)),
            "evidence_details": evidence, "explanation": explanation,
            "limitations": " ".join(dict.fromkeys(limitations)),
            "segments_analysed": len(chunks), "total_messages": len(messages),
            "analysis_mode": "fast", "prefilter_status": "escalated",
            "llm_calls": len(chunks), "candidate_message_count": candidate_count,
        }
