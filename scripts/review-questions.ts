/**
 * Question review script — evaluates every question in the DB against an
 * 8-dimension rubric using GPT-5.4 (Responses API) and saves results to `question_reviews`.
 *
 * Usage:
 *   Add OPENAI_API_KEY, VITE_SUPABASE_URL, and SUPABASE_SERVICE_ROLE_KEY to
 *   .env, then choose one of:
 *
 *   npm run review:questions                     — review all questions
 *   npm run review:questions:unreviewed          — skip already-reviewed questions
 *   tsx scripts/review-questions.ts --world="Pattern Path"
 *   tsx scripts/review-questions.ts --world="Number Balance" --limit=20
 *   tsx scripts/review-questions.ts --unreviewed-only --limit=50
 *   tsx scripts/review-questions.ts --ids=gen-sorting-stories-simplepictogram-d1-1,gen-sorting-stories-simplepictogram-d1-2
 */

import 'dotenv/config';
import OpenAI from 'openai';
import { createClient } from '@supabase/supabase-js';
import ws from 'ws';

// ---------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------
if (!process.env.OPENAI_API_KEY) throw new Error('Missing OPENAI_API_KEY in .env');
if (!process.env.VITE_SUPABASE_URL) throw new Error('Missing VITE_SUPABASE_URL in .env');
if (!process.env.SUPABASE_SERVICE_ROLE_KEY) throw new Error('Missing SUPABASE_SERVICE_ROLE_KEY in .env');

const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
const supabase = createClient(
  process.env.VITE_SUPABASE_URL!,
  process.env.SUPABASE_SERVICE_ROLE_KEY!,
  {
    realtime: { transport: ws as unknown as typeof WebSocket },
    auth: { persistSession: false, autoRefreshToken: false },
  },
);

// ---------------------------------------------------------------------------
// CLI flags
// ---------------------------------------------------------------------------
const WORLD_FILTER = process.argv.find((a) => a.startsWith('--world='))?.split('=')[1];
const UNREVIEWED_ONLY = process.argv.includes('--unreviewed-only');
const ID_FILTER = process.argv
  .find((a) => a.startsWith('--ids='))
  ?.split('=')[1]
  ?.split(',')
  .map((id) => id.trim())
  .filter(Boolean);
const LIMIT = parseInt(
  process.argv.find((a) => a.startsWith('--limit='))?.split('=')[1] ?? '9999',
  10,
);

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------
interface QuestionRow {
  id: string;
  world: string;
  skill: string;
  sub_skill: string;
  difficulty: number;
  prompt_text: string;
  audio_prompt_text: string;
  expected_time_ms: number;
  options: unknown;
  source: string | null;
  methodology_notes: string | null;
}

interface ReviewResult {
  score_curriculum_alignment: number;
  score_age_appropriateness: number;
  score_language_clarity: number;
  score_teacher_speak: number;
  score_option_quality: number;
  score_audio_accessibility: number;
  score_difficulty_calibration: number;
  score_pedagogical_intent: number;
  overall_score: number;
  passed: boolean;
  issues: string[];
  suggested_revision: string | null;
}

// ---------------------------------------------------------------------------
// System prompt
// ---------------------------------------------------------------------------
const SYSTEM_PROMPT = `You are a senior early-years mathematics educator reviewing questions for Mensa Math / Kahani Kids — a digital learning app for children aged 5–12. Your job is to evaluate each question against an 8-dimension rubric and return a JSON review.

## App context
- Children aged 5–12. Warm, playful, adventure-framed experience — never a test or exam.
- Teacher-speak is mandatory: celebrate effort, use growth-oriented language.
- Prohibited words: test, score, grade, wrong, fail, level, rank, beat, leaderboard, percentile.

## Rubric — score each dimension 1–5

1. **curriculum_alignment** (1–5)
   Does the \`source\` field cite a real, specific curriculum standard (EYFS ELG, Cambridge Primary Maths Stage, Singapore Math Framework, Mensa Junior, Vedic sutra, Soroban pedagogy)?
   Is the question genuinely aligned to that standard?
   5 = precise citation + strong alignment, 1 = vague or fabricated source.

2. **age_appropriateness** (1–5)
   Is the concept and language right for the stated \`ageBand\` or world?
   Would a child in that age range understand it without adult help?
   5 = perfectly pitched, 1 = too hard/easy or confusing vocabulary.

3. **language_clarity** (1–5)
   Is \`promptText\` clear, unambiguous, and completable without a diagram?
   5 = crystal clear standalone question, 1 = ambiguous or requires visual context.

4. **teacher_speak** (1–5)
   Does the question avoid exam/deficit language? None of: test, score, grade, wrong, fail, level, rank, beat, leaderboard.
   Is tone warm and playful?
   5 = exemplary teacher-speak, 1 = uses prohibited language.

5. **option_quality** (1–5)
   Are the 3 wrong options plausible distractors? Does each wrong option's \`misconceptionCode\` accurately describe why a child might choose it?
   5 = excellent distractors with accurate codes, 1 = obviously wrong options or mismatched codes.

6. **audio_accessibility** (1–5)
   Is \`audioPromptText\` fully read-aloud friendly — no references to "the picture", "the diagram", "above", "below", "left group", "right group"?
   5 = fully accessible without visual, 1 = requires visual context to answer.

7. **difficulty_calibration** (1–5)
   Does the cognitive demand match the stated \`difficulty\` (scale 1–10, where 1=very easy, 5=medium, 10=very hard)?
   5 = well-calibrated, 1 = significantly miscalibrated.

8. **pedagogical_intent** (1–5)
   Is \`methodology_notes\` accurate, specific, and genuinely helpful for an educator?
   Does it explain WHY this question aids learning?
   5 = insightful and specific, 1 = vague or generic.

## Passing criteria
passed = true when overall_score >= 3.5 AND no individual score is below 2.

Return ONLY a valid JSON object — no markdown, no explanation, no code fences. The JSON must match this exact schema:
{
  "score_curriculum_alignment": <integer 1-5>,
  "score_age_appropriateness": <integer 1-5>,
  "score_language_clarity": <integer 1-5>,
  "score_teacher_speak": <integer 1-5>,
  "score_option_quality": <integer 1-5>,
  "score_audio_accessibility": <integer 1-5>,
  "score_difficulty_calibration": <integer 1-5>,
  "score_pedagogical_intent": <integer 1-5>,
  "overall_score": <number to 1 decimal, average of all 8 scores>,
  "passed": <true if overall_score >= 3.5 AND no score below 2, else false>,
  "issues": [<string>, ...],
  "suggested_revision": <string or null>
}`;

// ---------------------------------------------------------------------------
// Fetch reviewed question IDs (PostgREST does not support subqueries in filters)
// ---------------------------------------------------------------------------
async function fetchReviewedQuestionIds(): Promise<Set<string>> {
  const ids = new Set<string>();
  let from = 0;
  const pageSize = 1000;

  while (true) {
    const { data, error } = await supabase
      .from('question_reviews')
      .select('question_id')
      .range(from, from + pageSize - 1);

    if (error) throw new Error(`Failed to fetch review IDs: ${error.message}`);
    if (!data?.length) break;

    for (const row of data) ids.add(row.question_id);
    if (data.length < pageSize) break;
    from += pageSize;
  }

  return ids;
}

// ---------------------------------------------------------------------------
// Fetch questions
// ---------------------------------------------------------------------------
async function fetchQuestions(): Promise<QuestionRow[]> {
  const reviewedIds = UNREVIEWED_ONLY ? await fetchReviewedQuestionIds() : null;

  let allQuestions: QuestionRow[] = [];
  let from = 0;
  const pageSize = 1000;

  while (true) {
    let query = supabase
      .from('questions')
      .select(
        'id, world, skill, sub_skill, difficulty, prompt_text, audio_prompt_text, expected_time_ms, options, source, methodology_notes',
      )
      .order('world')
      .order('difficulty')
      .range(from, from + pageSize - 1);

    if (WORLD_FILTER) {
      query = query.eq('world', WORLD_FILTER);
    }

    if (ID_FILTER?.length) {
      query = query.in('id', ID_FILTER);
    }

    const { data, error } = await query;
    if (error) throw new Error(`Failed to fetch questions: ${error.message}`);
    if (!data?.length) break;

    allQuestions = allQuestions.concat(data as QuestionRow[]);
    if (data.length < pageSize) break;
    from += pageSize;
  }

  if (UNREVIEWED_ONLY && reviewedIds) {
    allQuestions = allQuestions.filter((q) => !reviewedIds.has(q.id));
  }

  return allQuestions.slice(0, LIMIT);
}

// ---------------------------------------------------------------------------
// JSON extraction helper (reasoning models don't support response_format)
// ---------------------------------------------------------------------------
function extractJson(text: string): string {
  // Strip markdown code fences if present
  const match = text.match(/```(?:json)?\s*([\s\S]*?)```/);
  if (match) return match[1].trim();
  // Find first { ... } block
  const start = text.indexOf('{');
  const end = text.lastIndexOf('}');
  if (start !== -1 && end !== -1) return text.slice(start, end + 1);
  return text.trim();
}

// ---------------------------------------------------------------------------
// Review a single question with GPT-5.4 (Responses API)
// ---------------------------------------------------------------------------
async function reviewQuestion(q: QuestionRow): Promise<ReviewResult> {
  const payload = {
    id: q.id,
    world: q.world,
    skill: q.skill,
    subSkill: q.sub_skill,
    difficulty: q.difficulty,
    promptText: q.prompt_text,
    audioPromptText: q.audio_prompt_text,
    expectedTimeMs: q.expected_time_ms,
    options: q.options,
    source: q.source,
    methodology_notes: q.methodology_notes,
  };

  const response = await openai.responses.create({
    model: 'gpt-5.4',
    reasoning: { effort: 'medium' },
    instructions: SYSTEM_PROMPT,
    input: JSON.stringify(payload, null, 2),
  });

  const raw = response.output_text;
  if (!raw) throw new Error(`GPT-5.4 returned empty content for ${q.id}`);

  const parsed = JSON.parse(extractJson(raw)) as ReviewResult;

  // Defensive: recompute overall_score and passed server-side to guard against model drift
  const scores = [
    parsed.score_curriculum_alignment,
    parsed.score_age_appropriateness,
    parsed.score_language_clarity,
    parsed.score_teacher_speak,
    parsed.score_option_quality,
    parsed.score_audio_accessibility,
    parsed.score_difficulty_calibration,
    parsed.score_pedagogical_intent,
  ];
  const avg = scores.reduce((sum, s) => sum + s, 0) / scores.length;
  parsed.overall_score = Math.round(avg * 10) / 10;
  parsed.passed = parsed.overall_score >= 3.5 && scores.every((s) => s >= 2);

  return parsed;
}

// ---------------------------------------------------------------------------
// Save review result to Supabase
// ---------------------------------------------------------------------------
async function saveReview(questionId: string, result: ReviewResult): Promise<void> {
  const { error } = await supabase.from('question_reviews').upsert(
    {
      question_id: questionId,
      reviewed_by_model: 'gpt-5.4',
      reviewed_at: new Date().toISOString(),
      score_curriculum_alignment: result.score_curriculum_alignment,
      score_age_appropriateness: result.score_age_appropriateness,
      score_language_clarity: result.score_language_clarity,
      score_teacher_speak: result.score_teacher_speak,
      score_option_quality: result.score_option_quality,
      score_audio_accessibility: result.score_audio_accessibility,
      score_difficulty_calibration: result.score_difficulty_calibration,
      score_pedagogical_intent: result.score_pedagogical_intent,
      overall_score: result.overall_score,
      passed: result.passed,
      issues: result.issues,
      suggested_revision: result.suggested_revision ?? null,
    },
    { onConflict: 'question_id' },
  );

  if (error) throw new Error(`Supabase upsert failed for ${questionId}: ${error.message}`);
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
async function main(): Promise<void> {
  const filterDesc = [
    WORLD_FILTER ? `world="${WORLD_FILTER}"` : 'all worlds',
    ID_FILTER?.length ? `ids=${ID_FILTER.length}` : null,
    UNREVIEWED_ONLY ? 'unreviewed only' : 'all',
    LIMIT < 9999 ? `limit=${LIMIT}` : null,
  ]
    .filter(Boolean)
    .join(', ');

  console.log(`Mensa Math — question review (${filterDesc})\n`);

  const questions = await fetchQuestions();

  if (questions.length === 0) {
    console.log('No questions matched the filters. Nothing to review.');
    return;
  }

  console.log(`Reviewing ${questions.length} question(s) with GPT-5.4...\n`);

  let passed = 0;
  let failed = 0;
  let errors = 0;

  for (const q of questions) {
    try {
      const result = await reviewQuestion(q);
      await saveReview(q.id, result);

      const status = result.passed ? '✓' : '✗';
      const issuesSummary = result.issues?.length
        ? `— ${result.issues.slice(0, 3).join(', ')}`
        : '';
      console.log(
        `  [${status}] ${q.id}  overall: ${result.overall_score}/5${result.passed ? '' : ` ${issuesSummary}`}`,
      );

      if (result.passed) passed++; else failed++;
    } catch (err) {
      console.error(`  [!] ${q.id} — ${(err as Error).message}`);
      errors++;
    }

    // Rate-limit: reasoning models are slower, allow 2 s between requests
    await new Promise((r) => setTimeout(r, 2000));
  }

  console.log(`\nDone. ${passed} passed, ${failed} failed, ${errors} errors.`);
}

main().catch((err) => {
  console.error('Fatal:', err);
  process.exit(1);
});
