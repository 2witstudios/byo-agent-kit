//! Project the ACP v1 form subset the shared question cards can represent.
use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value, json};

use super::driver::str_at;
use super::{Decision, DriverError, Question, QuestionOption};

pub(super) struct Form {
    fields: Vec<Field>,
}

struct Field {
    question: Question,
    values: HashMap<String, Value>,
    required: bool,
    skip: Option<String>,
    /// The property that takes typed text for this choice: OpenCode pairs
    /// every question `q{i}` with a free-text `q{i}_custom`, which it takes
    /// over the choice when it is not empty.
    custom: Option<String>,
    /// Typed text goes with the choice [`OTHER`].
    other: bool,
    /// A number typed as text: whole numbers only when `integer`, within
    /// the schema's `minimum` and `maximum`.
    number: Option<Number>,
}

/// The suffixes of a free-text companion to a choice property: OpenCode's,
/// then Antigravity's and Droid's.
const CUSTOM_SUFFIXES: [&str; 3] = ["_custom", "__other", "_other"];

/// The choice Droid needs beside the typed text. The text stands for it, so
/// it is not offered.
const OTHER: &str = "other";

/// A string property with no choices of its own, so it takes typed text.
fn is_text(schema: &Value) -> bool {
    schema["type"] == "string"
        && schema.get("oneOf").is_none()
        && schema.get("anyOf").is_none()
        && schema.get("enum").is_none()
}

/// A property whose answer is picked from its listed choices (`oneOf`,
/// `anyOf` or `enum`, on itself or on an array's items), as OpenCode's
/// questions are.
fn is_choice(schema: &Value) -> bool {
    let choices = if schema["type"] == "array" {
        &schema["items"]
    } else {
        schema
    };
    ["oneOf", "anyOf", "enum"]
        .iter()
        .any(|key| choices[*key].is_array())
}

struct Number {
    integer: bool,
    minimum: Option<f64>,
    maximum: Option<f64>,
}

impl Number {
    fn value(&self, typed: &str) -> Option<Value> {
        let typed = typed.trim();
        let value: f64 = typed.parse().ok().filter(|n: &f64| n.is_finite())?;
        if self.minimum.is_some_and(|min| value < min)
            || self.maximum.is_some_and(|max| value > max)
        {
            return None;
        }
        if self.integer {
            typed.parse::<i64>().ok().map(Value::from)
        } else {
            serde_json::Number::from_f64(value).map(Value::Number)
        }
    }
}

impl Form {
    pub(super) fn parse(params: &Value) -> Option<Self> {
        if params["mode"] != "form" {
            return None;
        }
        let schema = &params["requestedSchema"];
        let properties = schema["properties"].as_object()?;
        if properties.len() > 16 || properties.is_empty() {
            return None;
        }
        let required: HashSet<&str> = schema["required"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        // A text property named after a choice property is that choice's
        // own answer, not a question of its own. Any other `_custom` field,
        // such as one beside a number, is a question of its own.
        let companion = |id: &str| {
            CUSTOM_SUFFIXES
                .iter()
                .filter_map(|suffix| id.strip_suffix(suffix))
                .any(|base| properties.get(base).is_some_and(is_choice))
                && is_text(&properties[id])
                && !required.contains(id)
        };
        let fields = properties
            .iter()
            .filter(|(id, _)| !companion(id))
            .map(|(id, field)| {
                let custom = CUSTOM_SUFFIXES
                    .iter()
                    .map(|suffix| format!("{id}{suffix}"))
                    .find(|custom| properties.contains_key(custom) && companion(custom));
                Field::parse(id, field, required.contains(id.as_str()), custom)
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self { fields })
    }

    pub(super) fn questions(&self) -> Vec<Question> {
        self.fields
            .iter()
            .map(|field| field.question.clone())
            .collect()
    }

    pub(super) fn answer(&self, decision: &Decision) -> Result<Value, DriverError> {
        if decision.answers.is_empty() && decision.option_id.is_none() && decision.text.is_none() {
            return Ok(json!({"action": "decline"}));
        }
        let invalid =
            || DriverError::InvalidDecision("The answers do not match this ACP form.".into());
        if decision.option_id.is_some()
            || decision.text.is_some()
            || decision.answers.len() != self.fields.len()
        {
            return Err(invalid());
        }
        let mut content = Map::new();
        for field in &self.fields {
            let id = &field.question.id;
            let answers = decision.answers.get(id).ok_or_else(invalid)?;
            if !field.required && answers.len() == 1 && field.skip.as_ref() == answers.first() {
                continue;
            }
            if answers.is_empty() || (!field.question.multi_select && answers.len() != 1) {
                return Err(invalid());
            }
            if let Some(custom) = &field.custom {
                let (chosen, typed): (Vec<_>, Vec<_>) = answers
                    .iter()
                    .partition(|answer| field.values.contains_key(*answer));
                let typed = typed
                    .iter()
                    .map(|text| text.trim())
                    .filter(|text| !text.is_empty())
                    .collect::<Vec<_>>()
                    .join(", ");
                if typed.len() > 8192 || (chosen.is_empty() && typed.is_empty()) {
                    return Err(invalid());
                }
                if !chosen.is_empty() {
                    let values: Vec<Value> = chosen
                        .iter()
                        .map(|label| field.values[*label].clone())
                        .collect();
                    let value = if field.question.multi_select {
                        Value::Array(values)
                    } else {
                        values[0].clone()
                    };
                    content.insert(id.clone(), value);
                }
                if !typed.is_empty() {
                    if field.other {
                        if field.question.multi_select {
                            if let Value::Array(values) = content
                                .entry(id.clone())
                                .or_insert_with(|| Value::Array(Vec::new()))
                            {
                                values.push(json!(OTHER));
                            }
                        } else {
                            content.insert(id.clone(), json!(OTHER));
                        }
                    }
                    content.insert(custom.clone(), Value::String(typed));
                }
                continue;
            }
            let values = answers
                .iter()
                .map(|answer| {
                    if let Some(number) = &field.number {
                        number.value(answer)
                    } else if field.question.allow_custom
                        && !answer.trim().is_empty()
                        && answer.len() <= 8192
                    {
                        Some(Value::String(answer.clone()))
                    } else {
                        field.values.get(answer).cloned()
                    }
                })
                .collect::<Option<Vec<_>>>()
                .ok_or_else(invalid)?;
            let value = if field.question.multi_select {
                Value::Array(values)
            } else {
                values[0].clone()
            };
            content.insert(id.clone(), value);
        }
        Ok(json!({"action": "accept", "content": content}))
    }
}

impl Field {
    fn parse(id: &str, schema: &Value, required: bool, custom: Option<String>) -> Option<Self> {
        let mut other = false;
        let mut options = Vec::new();
        let mut values = HashMap::new();
        let multi_select = schema["type"] == "array";
        let choices = if multi_select {
            &schema["items"]
        } else {
            schema
        };
        let mut add = |label: &str, description: &str, value: Value| {
            if label.is_empty() || values.insert(label.to_owned(), value).is_some() {
                return None;
            }
            options.push(QuestionOption {
                label: label.to_owned(),
                description: description.to_owned(),
            });
            Some(())
        };
        match str_at(schema, "type") {
            "boolean" => {
                add("Yes", "", json!(true))?;
                add("No", "", json!(false))?;
            }
            "array" | "string" => {
                if let Some(entries) = choices["oneOf"]
                    .as_array()
                    .or_else(|| choices["anyOf"].as_array())
                {
                    for choice in entries {
                        let value = choice["const"].as_str()?;
                        if custom.is_some() && value == OTHER {
                            other = true;
                            continue;
                        }
                        let title = choice["title"].as_str().unwrap_or(value);
                        add(title, str_at(choice, "description"), json!(value))?;
                    }
                } else if let Some(entries) = choices["enum"].as_array() {
                    for entry in entries {
                        let value = entry.as_str()?;
                        if custom.is_some() && value == OTHER {
                            other = true;
                            continue;
                        }
                        add(value, "", entry.clone())?;
                    }
                } else if multi_select {
                    return None;
                }
            }
            "number" | "integer" => {}
            _ => return None,
        }
        let number = matches!(str_at(schema, "type"), "number" | "integer").then(|| Number {
            integer: schema["type"] == "integer",
            minimum: schema["minimum"].as_f64(),
            maximum: schema["maximum"].as_f64(),
        });
        let allow_custom = (str_at(schema, "type") == "string" && options.is_empty())
            || custom.is_some()
            || number.is_some();
        let skip = (!required).then(|| {
            let mut label = "Skip this field".to_owned();
            while values.contains_key(&label) {
                label.push('.');
            }
            options.push(QuestionOption {
                label: label.clone(),
                description: String::new(),
            });
            label
        });
        let title = str_at(schema, "title");
        let question = Question {
            id: id.to_owned(),
            header: title.to_owned(),
            question: schema["description"]
                .as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or(if title.is_empty() { id } else { title })
                .to_owned(),
            options,
            multi_select,
            allow_custom,
            secret: false,
        };
        Some(Self {
            question,
            values,
            required,
            skip,
            custom,
            other,
            number,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn form() -> Form {
        Form::parse(&json!({"mode": "form", "requestedSchema": {
            "type": "object",
            "properties": {
                "count": {"type": "integer", "title": "How many", "minimum": 1, "maximum": 10},
                "ratio": {"type": "number", "title": "Ratio"},
            },
            "required": ["count"],
        }}))
        .expect("numbers are typed answers")
    }

    fn decision(count: &str, ratio: &str) -> Decision {
        Decision {
            answers: BTreeMap::from([
                ("count".to_owned(), vec![count.to_owned()]),
                ("ratio".to_owned(), vec![ratio.to_owned()]),
            ]),
            ..Default::default()
        }
    }

    #[test]
    fn given_number_fields_should_ask_for_typed_text() {
        let questions = form().questions();
        assert!(questions.iter().all(|q| q.allow_custom));
        assert_eq!(questions[0].header, "How many");
        assert!(
            questions[0].options.is_empty(),
            "a required number has no skip"
        );
        assert_eq!(
            questions[1].options.len(),
            1,
            "an optional one can be skipped"
        );
    }

    #[test]
    fn given_typed_numbers_should_send_numbers() {
        let answer = form().answer(&decision(" 3 ", "0.5")).unwrap();
        assert_eq!(
            answer,
            json!({"action": "accept", "content": {"count": 3, "ratio": 0.5}})
        );
        let skipped = form().answer(&decision("3", "Skip this field")).unwrap();
        assert_eq!(
            skipped,
            json!({"action": "accept", "content": {"count": 3}})
        );
    }

    #[test]
    fn given_text_that_is_not_a_fitting_number_should_refuse_it() {
        for count in ["three", "2.5", "0", "11", ""] {
            assert!(form().answer(&decision(count, "1")).is_err(), "{count:?}");
        }
        assert!(form().answer(&decision("2", "NaN")).is_err());
    }

    #[test]
    fn given_a_custom_named_text_field_beside_a_number_should_ask_both_questions() {
        // given: an ordinary form, not OpenCode's choice-and-custom pair
        let form = Form::parse(&json!({"mode": "form", "requestedSchema": {
            "type": "object",
            "properties": {
                "count": {"type": "integer", "title": "How many"},
                "count_custom": {"type": "string", "title": "Label"},
            },
            "required": ["count"],
        }}))
        .expect("a number and a text field");

        // when
        let ids: Vec<_> = form.questions().into_iter().map(|q| q.id).collect();
        let answer = form.answer(&Decision {
            answers: BTreeMap::from([
                ("count".to_owned(), vec!["3".to_owned()]),
                ("count_custom".to_owned(), vec!["apples".to_owned()]),
            ]),
            ..Default::default()
        });

        // then
        assert_eq!(ids, ["count", "count_custom"]);
        assert_eq!(
            answer.unwrap(),
            json!({"action": "accept", "content": {"count": 3, "count_custom": "apples"}})
        );
    }
}
