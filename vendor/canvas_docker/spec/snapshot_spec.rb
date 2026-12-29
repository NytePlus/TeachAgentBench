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
end
