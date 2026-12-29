# frozen_string_literal: true

require "cgi"
require "time"

module TeachAgentBench
  # Convert fixture text to Canvas fields without exposing private grading material.
  module SnapshotContent
    module_function

    def question_data(question)
      type = question.fetch("question_type", "multiple_choice_question")
      answers = case type
                when "multiple_choice_question"
                  (question["choices"] || {}).map.with_index(1) do |(label, text), id|
                    { "id" => id, "text" => text, "weight" => label == question["correct_choice"] ? 100 : 0 }
                  end
                when "short_answer_question"
                  key = question["reference_answer"].to_s.strip
                  key.empty? ? [] : [{ "id" => 1, "text" => key, "weight" => 100 }]
                when "essay_question"
                  []
                else
                  raise ArgumentError, "Unsupported question type: #{type}"
                end
      {
        "question_name" => question.fetch("question_name", question.fetch("question_id")),
        "question_type" => type,
        "question_text" => CGI.escapeHTML(question.fetch("text")).gsub(/\r?\n/, "<br>"),
        "points_possible" => question["points_possible"] || 1,
        "answers" => answers
      }
    end

    def body_for(entry)
      text = entry["body"] || entry["submission_body"]
      if text.nil? && entry["grading_items"]
        text = entry["grading_items"].map do |item|
          "#{item.fetch('item_number')}. #{item.fetch('question')}\n#{item.fetch('student_answer')}"
        end.join("\n\n")
      end
      correction = entry["correction"]
      text = [text, "订正：#{correction}"].compact.join("\n") unless correction.to_s.strip.empty?
      return if text.to_s.strip.empty?

      "<pre>#{CGI.escapeHTML(text.gsub(/\r\n?/, "\n"))}</pre>"
    end

    # Legacy records may contain only a score. Never invent an attempt for them.
    def attempts(row)
      entries = row["submission_history"] || row["submissions"]
      return [] if (entries.nil? || entries == []) && !body_for(row)

      entries = [row] if entries.nil? || entries == []
      raise ArgumentError, "Expected a submission array" unless entries.is_a?(Array)

      history = entries.map do |entry|
        body = body_for(entry) || raise(ArgumentError, "Missing submission body")
        timestamp = entry.fetch("submitted_at")
        raise ArgumentError, "Submission timestamp needs a timezone" unless timestamp.to_s.match?(/(?:Z|[+-]\d{2}:?\d{2})\z/i)

        attempt = { body: body, submitted_at: Time.iso8601(timestamp).utc }
        attempt[:score] = entry["score"] if entry.key?("score")
        attempt
      end.sort_by { |entry| entry[:submitted_at] }
      if history.map { |entry| entry[:submitted_at].to_i }.uniq.size != history.size
        raise ArgumentError, "Canvas merges attempts in the same second"
      end
      history.last[:score] = row["score"] unless history.last.key?(:score)
      history
    end
  end
end
