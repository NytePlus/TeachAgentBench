# frozen_string_literal: true

require File.join(ENV.fetch("APP_HOME"), "spec/spec_helper")
require_relative "../snapshot"

describe TeachAgentBench::Snapshot do
  let(:teacher) { User.create!(name: "Teacher", workflow_state: "registered") }

  it "finds the login created on Site Admin by db:configure_admin" do
    Account.site_admin.pseudonyms.create!(user: teacher, unique_id: ENV.fetch("CANVAS_LMS_ADMIN_EMAIL"))

    expect(described_class.admin_user(Account.default)).to eq(teacher)
  end

  let(:source) do
    {
      "students" => {"s1" => {"name" => "Synthetic Student"}},
      "enrollments" => {"e1" => {"student_id" => "s1", "course_id" => "c1", "course_name" => "Synthetic Course"}},
      "assignment_records" => {"a1s1" => {"assignment_id" => "a1", "student_id" => "s1", "course_id" => "c1", "title" => "Assignment", "max_score" => 10, "score" => 7}},
      "quiz_records" => {"q1" => {"course_id" => "c1", "title" => "Quiz", "questions" => [{"question_id" => "question1", "text" => "2 + 2?", "choices" => {"A" => "4", "B" => "5"}, "correct_choice" => "A"}]}},
      "quiz_attempts" => {}
    }
  end

  it "reuses namespaced records and exports persisted grades" do
    account = Account.default
    importer = described_class.new(account:, source:, teacher:, prefix: "snapshot_spec")
    first = importer.seed
    second = importer.seed
    expect(second.slice("courses", "students", "assignments", "quizzes")).to eq(first.slice("courses", "students", "assignments", "quizzes"))
    expect(second["unsupported_snapshot_fields"]).to include("quiz_attempts")
    course = importer.export.fetch("courses").fetch("c1")
    assignment = course.fetch("assignments").find { |row| row["sis_source_id"] == "snapshot_spec:a1" }
    expect(assignment.fetch("submissions").first.fetch("score")).to eq(7)
    expect(course.fetch("quizzes").length).to eq(1)
    expect(course.fetch("quizzes").first.fetch("questions").length).to eq(1)
  end

  it "keeps unrelated Canvas courses out of exports" do
    account = Account.default
    account.courses.create!(name: "Unrelated", sis_source_id: "unrelated")
    importer = described_class.new(account:, source:, teacher:, prefix: "snapshot_scope")
    importer.seed
    expect(importer.export.fetch("courses").keys).to eq(["c1"])
  end

  let(:importer) { described_class.new(account: Account.default, source:, teacher:, prefix: "snapshot_mixed") }
  let(:record) { source.fetch("assignment_records").fetch("a1s1") }

  def exported_course
    JSON.parse(JSON.generate(importer.export)).fetch("courses").fetch("c1")
  end

  def exported_submission
    exported_course.fetch("assignments").find { |row| row["sis_source_id"] == "snapshot_mixed:a1" }
                   .fetch("submissions").first
  end

  it "round trips mixed questions, including a quiz seeded before the fix" do
    questions = source["quiz_records"]["q1"]["questions"]
    first = importer.seed
    questions.first.merge!("question_type" => "short_answer_question", "reference_answer" => "4", "points_possible" => 2.5)
    questions << { "question_id" => "proof", "question_type" => "essay_question", "text" => "证明 x < y",
                   "reference_answer" => "private solution", "points_possible" => nil }
    questions << { "question_id" => "choice", "text" => "选择", "choices" => { "A" => "1", "B" => "2" }, "correct_choice" => "B" }
    questions << { "question_id" => "unknown", "text" => "待复核", "choices" => { "A" => "1", "B" => "2" } }
    second = importer.seed
    expect(second.dig("quiz_questions", "q1", "question1")).to eq(first.dig("quiz_questions", "q1", "question1"))
    expect(second["questions_needing_keys"]).to eq([["q1", "unknown"]])
    expect(importer.seed["quiz_questions"]).to eq(second["quiz_questions"])
    items = exported_course.fetch("quizzes").first.fetch("questions")
    types = %w[short_answer_question essay_question multiple_choice_question multiple_choice_question]
    expect(items.pluck("question_type")).to eq(types)
    expect(items.pluck("points_possible")).to eq([2.5, 1, 1, 1])
    expect(items[0]["answers"].pluck("text")).to eq(["4"])
    expect(items[1]["answers"]).to be_empty
    expect(items[1].to_s).not_to include("private solution")
    expect(items[2]["answers"].pluck("weight")).to eq([0, 100])
    expect(items[3]["answers"].pluck("weight")).to eq([0, 0])
    published = Quizzes::Quiz.find(second.dig("quizzes", "q1")).quiz_data
    expect(published.map { |q| q[:question_type] }).to eq(types)
  end

  it "appends corrections once, preserves per-attempt grades and rejects rewritten history" do
    record.delete("score")
    history = record["submission_history"] = [
      { "submitted_at" => "2026-01-01T08:00:00Z", "body" => "x < 1", "score" => 0 }
    ]
    importer.seed
    history << { "submitted_at" => "2026-01-02T08:00:00Z", "correction" => "x > 1", "score" => 9 }
    importer.seed
    before = exported_submission
    importer.seed
    expect(exported_submission).to eq(before)
    expect(before["score"]).to eq(9)
    attempts = before.fetch("submission_history")
    expect(attempts.pluck("attempt")).to eq([1, 2])
    expect(attempts.pluck("score")).to eq([0, 9])
    expect(attempts.pluck("body").map { |text| CGI.unescapeHTML(text) }).to eq(["<pre>x < 1</pre>", "<pre>订正：x > 1</pre>"])
    expect(attempts.pluck("submitted_at").map { |t| Time.iso8601(t) }).to eq(history.map { |entry| Time.iso8601(entry["submitted_at"]) })
    history.first["body"] = "changed"
    expect { importer.seed }.to raise_error(/submission conflict/)
    expect(exported_submission).to eq(before)
  end

  it "imports ungraded item answers without the key or rubric" do
    record.delete("score")
    record["submitted_at"] = "2026-01-01T00:00:00Z"
    record["grading_items"] = [{ "item_number" => 1, "question" => "求解", "student_answer" => "未完成",
                                 "reference_answer" => "secret", "rubric" => "private" }]
    2.times { importer.seed }
    submission = exported_submission
    expect(submission["score"]).to be_nil
    expect(submission["body"]).to eq("<pre>1. 求解\n未完成</pre>")
    expect(submission["submission_history"].length).to eq(1)
  end
end
