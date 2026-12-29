# frozen_string_literal: true

require "minitest/autorun"
require_relative "../snapshot"

class SnapshotContentTest < Minitest::Test
  Content = TeachAgentBench::SnapshotContent

  def test_choice_labels_points_and_missing_keys
    question = { "question_id" => "q", "text" => "x < y", "points_possible" => 0,
                 "choices" => { "A" => "1", "B" => "2" }, "correct_choice" => "B" }
    data = Content.question_data(question)
    assert_equal "multiple_choice_question", data["question_type"]
    assert_equal "x &lt; y", data["question_text"]
    assert_equal 0, data["points_possible"]
    assert_equal [0, 100], data["answers"].map { |answer| answer["weight"] }
    question.delete("correct_choice")
    assert_equal [0, 0], Content.question_data(question)["answers"].map { |answer| answer["weight"] }
  end

  def test_free_response_and_unknown_types
    question = { "question_id" => "q", "text" => "求解", "points_possible" => nil,
                 "question_type" => "short_answer_question", "reference_answer" => "x=1" }
    data = Content.question_data(question)
    assert_equal 1, data["points_possible"]
    assert_equal ["x=1"], data["answers"].map { |answer| answer["text"] }
    assert_empty Content.question_data(question.merge("reference_answer" => nil))["answers"]
    essay = Content.question_data(question.merge("question_type" => "essay_question"))
    assert_empty essay["answers"]
    refute_includes essay.to_s, "x=1"
    assert_raises(ArgumentError) { Content.question_data(question.merge("question_type" => "typo")) }
  end

  def test_legacy_grade_and_item_privacy
    assert_empty Content.attempts("score" => 0)
    item = { "item_number" => 1, "question" => "求解", "student_answer" => "<x>",
             "rubric" => "private", "reference_answer" => "secret" }
    entry = Content.attempts("submitted_at" => "2026-01-01T00:00:00Z", "grading_items" => [item]).first
    assert_equal "<pre>1. 求解\n&lt;x&gt;</pre>", entry[:body]
    assert_nil entry[:score]
  end

  def test_history_order_and_collision
    first = { "submitted_at" => "2026-01-01T08:00:00+08:00", "body" => "first", "score" => 0 }
    last = { "submitted_at" => "2026-01-01T00:00:01Z", "correction" => "second" }
    row = { "submission_history" => [last, first], "score" => 9 }
    entries = Content.attempts(row)
    assert_equal [0, 9], entries.map { |entry| entry[:score] }
    assert_equal "<pre>订正：second</pre>", entries.last[:body]
    last["submitted_at"] = "2026-01-01T00:00:00.1Z"
    assert_raises(ArgumentError) { Content.attempts(row) }
  end

  Attempt = Struct.new(:submission_type, :body, :submitted_at, :score, :submission_history, keyword_init: true) do
    def attributes
      to_h.transform_keys(&:to_s)
    end
  end

  # Exercise the adapter against the small subset of the assignment API it uses.
  class AssignmentDouble
    def initialize
      @history = []
    end

    def submissions
      self
    end

    def find_by(user_id:)
      @history.last
    end

    alias find_by! find_by

    def submit_homework(_user, **fields)
      @history << Attempt.new(**fields, submission_history: @history)
    end

    def grade_student(_user, score:, grader:)
      @history.last.score = score
    end
  end

  def test_replay_and_readback
    adapter = TeachAgentBench::Snapshot.new(account: nil, source: {})
    assignment = AssignmentDouble.new
    user = Struct.new(:id).new(1)
    row = { "submission_history" => [
      { "body" => "x < 1", "submitted_at" => "2026-01-01T00:00:00Z", "score" => 0 },
      { "correction" => "x > 1", "submitted_at" => "2026-01-02T00:00:00Z", "score" => 9 }
    ] }
    history = Content.attempts(row)
    adapter.send(:import_submission, assignment, user, history.take(1), nil)
    2.times { adapter.send(:import_submission, assignment, user, history, nil) }
    result = adapter.send(:export_submission, assignment.find_by(user_id: 1))
    assert_equal [0, 9], result["submission_history"].map { |entry| entry["score"] }
    assert_equal "<pre>订正：x &gt; 1</pre>", result["body"]
    history.first[:body] = "rewritten"
    assert_raises(RuntimeError) { adapter.send(:import_submission, assignment, user, history, nil) }
  end
end
