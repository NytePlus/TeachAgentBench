# frozen_string_literal: true

require "json"
require "fileutils"
require "digest"
require_relative "snapshot_content"

module TeachAgentBench
  # Imports the synthetic LMS subset with stable, namespaced SIS/migration IDs.
  # This is a development fixture importer, not a production data migration.
  class Snapshot
    SUPPORTED_FIELDS = %w[students enrollments assignment_records quiz_records].freeze

    def initialize(account:, source:, prefix: "teachagentbench", teacher: nil)
      raise ArgumentError, "Invalid SIS prefix" unless prefix.match?(/\A[a-zA-Z0-9_-]+\z/)

      @account = account
      @source = source
      @prefix = prefix
      @teacher = teacher
    end

    def seed
      @map = %w[courses students assignments quizzes quiz_questions].to_h { |key| [key, {}] }
      ActiveRecord::Base.transaction do
        @map["questions_needing_keys"] = []
        seed_courses
        seed_students
        seed_enrollments
        seed_assignments
        seed_quizzes
      end
      @map.merge(
        "schema_version" => "1.0",
        "account_id" => @account.id,
        "sis_prefix" => @prefix,
        "source_sha256" => Digest::SHA256.hexdigest(JSON.generate(@source)),
        "unsupported_snapshot_fields" => @source.keys - SUPPORTED_FIELDS
      )
    end

    # Export only the namespaced courses, but include objects created by agents
    # inside those courses. Runtime IDs remain explicit for downstream scoring.
    def export
      courses = @account.courses.where(sis_source_id: source_course_ids.map { |id| sis(id) })
      {
        "schema_version" => "1.0",
        "account_id" => @account.id,
        "sis_prefix" => @prefix,
        "courses" => courses.to_h do |course|
          [course.sis_source_id.delete_prefix("#{@prefix}:"), {
            "canvas_id" => course.id,
            "name" => course.name,
            "enrollments" => course.enrollments.map { |e| e.attributes.slice("id", "user_id", "type", "workflow_state") },
            "assignments" => course.assignments.map do |assignment|
              assignment.attributes.slice("id", "sis_source_id", "title", "points_possible", "workflow_state").merge(
                "submissions" => assignment.submissions.map { |submission| export_submission(submission) }
              )
            end,
            "quizzes" => course.quizzes.map do |quiz|
              quiz.attributes.slice("id", "title", "migration_id", "workflow_state").merge(
                "questions" => quiz.quiz_questions.order(:position).map { |item| item.question_data.to_hash }
              )
            end,
            "pages" => course.wiki.wiki_pages.map { |p| p.attributes.slice("id", "title", "body", "workflow_state") },
            "announcements" => course.announcements.map { |a| a.attributes.slice("id", "title", "message", "workflow_state") }
          }]
        end
      }
    end

    # db:configure_admin creates new logins on Site Admin, even though
    # courses and the admin's teaching enrollment belong to the root account.
    def self.admin_user(account)
      email = ENV.fetch("CANVAS_LMS_ADMIN_EMAIL")
      login = Account.site_admin.pseudonyms.active.by_unique_id(email).first ||
              account.pseudonyms.active.by_unique_id(email).first
      login&.user || raise("Canvas admin user is missing; run canvas-init first")
    end

    def self.run_from_env
      source = JSON.parse(File.read(ENV.fetch("TEACHAGENT_SNAPSHOT")))
      account = Account.find(ENV.fetch("TEACHAGENT_ACCOUNT_ID", "1"))
      teacher = admin_user(account)

      instance = new(account: account, source: source, prefix: ENV.fetch("TEACHAGENT_SIS_PREFIX", "teachagentbench"), teacher: teacher)
      action = ENV.fetch("TEACHAGENT_ACTION", "seed")
      if action == "seed"
        result = instance.seed
        path = ENV.fetch("TEACHAGENT_ID_MAP")
      elsif action == "export"
        result = instance.export
        path = ENV.fetch("TEACHAGENT_EXPORT")
      else
        raise ArgumentError, "Unknown snapshot action: #{action}"
      end
      FileUtils.mkdir_p(File.dirname(path))
      temporary = "#{path}.tmp"
      File.write(temporary, JSON.pretty_generate(result))
      File.rename(temporary, path)
      puts "TeachAgentBench #{action} saved to #{path}"
    end

    private

    def sis(id)
      "#{@prefix}:#{id}"
    end

    def source_course_ids
      @source.fetch("enrollments").values.map { |row| row.fetch("course_id") }.uniq
    end

    def seed_courses
      @source.fetch("enrollments").values.uniq { |row| row.fetch("course_id") }.each do |row|
        id = row.fetch("course_id")
        course = @account.courses.find_or_initialize_by(sis_source_id: sis(id))
        course.assign_attributes(name: row.fetch("course_name", id), course_code: id, workflow_state: "available")
        course.save!
        course.enroll_teacher(@teacher, enrollment_state: "active") if @teacher
        @map["courses"][id] = course.id
      end
    end

    def seed_students
      @source.fetch("students").each do |id, row|
        pseudonym = @account.pseudonyms.find_by(sis_user_id: sis(id))
        if pseudonym
          user = pseudonym.user
        else
          user = User.create!(name: row.fetch("name"), workflow_state: "registered")
          @account.pseudonyms.create!(user: user, unique_id: "#{@prefix}.#{id}", sis_user_id: sis(id))
        end
        @map["students"][id] = user.id
      end
    end

    def seed_enrollments
      @source.fetch("enrollments").each_value do |row|
        course = Course.find(@map["courses"].fetch(row.fetch("course_id")))
        user = User.find(@map["students"].fetch(row.fetch("student_id")))
        course.enroll_student(user, enrollment_state: row.fetch("enrollment_state", "active"))
      end
    end

    def seed_assignments
      @source.fetch("assignment_records").each_value do |row|
        source_id = row.fetch("assignment_id")
        course = Course.find(@map["courses"].fetch(row.fetch("course_id")))
        assignment = course.assignments.find_or_initialize_by(sis_source_id: sis(source_id))
        assignment.assign_attributes(
          title: row.fetch("title"), points_possible: row.fetch("max_score", 100),
          grading_type: "points", submission_types: "online_text_entry"
        )
        assignment.save! if assignment.changed?
        @map["assignments"][source_id] = assignment.id
        history = SnapshotContent.attempts(row)
        next if history.empty? && row["score"].nil?

        user = User.find(@map["students"].fetch(row.fetch("student_id")))
        import_submission(assignment, user, history, row["score"])
      end
    end

    def persisted_attempts(submission)
      return [] unless submission&.submitted_at

      submission.submission_history.select(&:submitted_at)
    end

    def submission_fields(submission)
      fields = submission.attributes.slice("id", "user_id", "attempt", "submission_type", "body",
                                          "score", "grade", "submitted_at", "workflow_state",
                                          "grade_matches_current_submission")
      fields["submitted_at"] = submission.submitted_at&.utc&.iso8601(6)
      # Canvas retains the previous grade until a correction is graded.
      fields.merge!("score" => nil, "grade" => nil) if fields["grade_matches_current_submission"] == false
      fields
    end

    def export_submission(submission)
      submission_fields(submission).merge(
        "submission_history" => persisted_attempts(submission).map { |attempt| submission_fields(attempt) }
      )
    end

    def import_submission(assignment, user, history, score)
      current = assignment.submissions.find_by(user_id: user.id)
      if history.empty?
        return if current&.score == score
        raise "Cannot apply a legacy grade over submitted work" if current&.submitted_at

        assignment.grade_student(user, score: score, grader: @teacher)
        return
      end

      existing = persisted_attempts(current)
      verify_attempts(existing, history)
      history.drop(existing.size).each do |entry|
        assignment.submit_homework(user, submission_type: "online_text_entry",
                                   body: entry[:body], submitted_at: entry[:submitted_at])
        assignment.grade_student(user, score: entry[:score], grader: @teacher) unless entry[:score].nil?
      end
      saved = persisted_attempts(assignment.submissions.find_by!(user_id: user.id))
      raise "Canvas submission count mismatch" unless saved.size == history.size

      verify_attempts(saved, history)
    end

    # Only append to an exact prefix. Conflicts roll back the entire seed.
    def verify_attempts(actual, expected)
      actual.each_with_index do |attempt, index|
        entry = expected[index]
        next if entry && attempt.submission_type == "online_text_entry" &&
                attempt.submitted_at.to_i == entry[:submitted_at].to_i &&
                CGI.unescapeHTML(attempt.body.to_s) == CGI.unescapeHTML(entry[:body]) &&
                submission_fields(attempt)["score"] == entry[:score]

        raise "Canvas submission conflict at attempt #{index + 1}"
      end
    end

    def seed_quizzes
      @source.fetch("quiz_records").each do |id, row|
        course = Course.find(@map["courses"].fetch(row.fetch("course_id")))
        quiz = course.quizzes.find_or_initialize_by(migration_id: sis(id))
        quiz.title = row.fetch("title")
        quiz.quiz_type = "practice_quiz"
        quiz.save! if quiz.changed?
        questions_changed = false
        @map["quizzes"][id] = quiz.id
        @map["quiz_questions"][id] = {}
        row.fetch("questions", []).each_with_index do |question, index|
          question_id = question.fetch("question_id")
          item = quiz.quiz_questions.find_or_initialize_by(migration_id: sis("#{id}:#{question_id}"))
          item.position = index + 1
          data = SnapshotContent.question_data(question)
          missing_key = data["question_type"] != "essay_question" &&
                        data["answers"].none? { |answer| answer["weight"] == 100 }
          @map["questions_needing_keys"] << [id, question_id] if missing_key
          item.question_data = data
          if missing_key && data["question_type"] == "multiple_choice_question"
            # Canvas's MultipleChoice parser assigns 100 to the first option
            # when no key exists. Undo that inference before saving.
            normalized = item.question_data.to_hash.deep_dup
            normalized["answers"].each { |answer| answer["weight"] = 0 }
            item["question_data"] = normalized
          end
          if item.new_record? || item.changed?
            item.save!
            questions_changed = true
          end
          @map["quiz_questions"][id][question_id] = item.id
        end
        next if quiz.available? && !questions_changed

        quiz.reload
        if quiz.available?
          quiz.generate_quiz_data
          quiz.save!
        else
          quiz.publish!
        end
      end
    end
  end
end
