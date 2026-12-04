#include "parsers.h"

bool is_inkling_template(const std::string & src) {
    return src.find("<|message_user|>") != std::string::npos &&
           src.find("<|content_image|>") != std::string::npos;
}

// O(1) recognizer for `<prefix><kind><digits>__` at `p`, bounded by `limit`.
static bool inkling_parse_placeholder(
        const std::string & s,
        size_t              p,
        size_t              limit,
        const std::string & prefix,
        char                kind,
        size_t              table_size,
        size_t &            out_idx,
        size_t &            out_len) {
    const size_t min_len = prefix.size() + 4; // prefix + kind + >=1 digit + "__"
    if (p + min_len > limit || s[p + prefix.size()] != kind) {
        return false;
    }
    size_t q = p + prefix.size() + 1;
    if (q >= limit || s[q] < '0' || s[q] > '9') {
        return false;
    }
    size_t idx = 0;
    while (q < limit && s[q] >= '0' && s[q] <= '9') {
        const size_t digit = static_cast<size_t>(s[q] - '0');
        if (idx > (table_size - 1) / 10) {
            return false;
        }
        idx = idx * 10 + digit;
        if (idx >= table_size) {
            return false;
        }
        ++q;
    }
    if (q + 2 > limit || s[q] != '_' || s[q + 1] != '_') {
        return false;
    }
    out_idx = idx;
    out_len = (q + 2) - p;
    return true;
}

// Find the next valid `<prefix><kind><idx>__` in `[start, limit)` in linear time.
static size_t inkling_find_next_placeholder(
        const std::string & s,
        size_t              start,
        size_t              limit,
        const std::string & prefix,
        char                kind,
        size_t              table_size,
        size_t &            out_idx,
        size_t &            out_len) {
    if (prefix.empty() || table_size == 0 || start >= limit) {
        return std::string::npos;
    }
    size_t cur = start;
    while (cur < limit) {
        const size_t p = s.find(prefix, cur);
        if (p == std::string::npos || p >= limit) {
            return std::string::npos;
        }
        if (inkling_parse_placeholder(s, p, limit, prefix, kind, table_size, out_idx, out_len)) {
            return p;
        }
        cur = p + 1;
    }
    return std::string::npos;
}

// the template makes one message block per content part, but a media marker comes inside the text of a message
// <header><|content_text|>{media}text<|end_message|> --> <header>{media}<|end_message|><header><|content_text|>text<|end_message|>
static void inkling_split_media(
        std::string &                    prompt,
        const std::string &              prefix,
        const std::vector<std::string> & media_nonces) {
    const std::string TEXT = "<|content_text|>";
    const std::string END  = "<|end_message|>";

    if (prefix.empty() || media_nonces.empty()) {
        return;
    }

    size_t dummy_idx = 0;
    size_t dummy_len = 0;
    if (inkling_find_next_placeholder(prompt, 0, prompt.size(), prefix, 'M', media_nonces.size(), dummy_idx, dummy_len) == std::string::npos) {
        return;
    }

    std::string out;
    out.reserve(prompt.size() + 64);

    size_t pos = 0;
    while (true) {
        const size_t text_pos = prompt.find(TEXT, pos);
        if (text_pos == std::string::npos) {
            break;
        }
        const size_t body_pos = text_pos + TEXT.size();
        const size_t end_pos  = prompt.find(END, body_pos);
        if (end_pos == std::string::npos) {
            break;
        }

        size_t first_idx = 0;
        size_t first_len = 0;
        const size_t media_beg = inkling_find_next_placeholder(prompt, body_pos, end_pos, prefix, 'M', media_nonces.size(), first_idx, first_len);
        const bool   has_media = media_beg != std::string::npos;

        const size_t header_pos = has_media ? prompt.rfind("<|message_", text_pos) : std::string::npos;
        if (!has_media || header_pos == std::string::npos || header_pos < pos) {
            out.append(prompt, pos, end_pos + END.size() - pos);
            pos = end_pos + END.size();
            continue;
        }

        out.append(prompt, pos, header_pos - pos);
        const std::string header = prompt.substr(header_pos, text_pos - header_pos);

        size_t cur = body_pos;
        while (cur < end_pos) {
            size_t idx = 0;
            size_t plen = 0;
            const size_t beg      = inkling_find_next_placeholder(prompt, cur, end_pos, prefix, 'M', media_nonces.size(), idx, plen);
            const bool   is_media = beg == cur;
            const size_t len      = is_media ? plen : (beg == std::string::npos ? end_pos - cur : beg - cur);
            out += header;
            if (is_media) {
                out += media_nonces[idx];
            } else {
                out += TEXT;
                out.append(prompt, cur, len);
            }
            out += END;
            cur += len;
        }

        pos = end_pos + END.size();
    }

    out.append(prompt, pos, std::string::npos);
    prompt = std::move(out);
}

static void inkling_restore_text_nonces(
        std::string &                    prompt,
        const std::string &              prefix,
        const std::vector<std::string> & text_nonces) {
    if (prefix.empty() || text_nonces.empty()) {
        return;
    }
    // Single O(N) left-to-right non-recursive pass so restored user prose is never rescanned.
    std::string out;
    out.reserve(prompt.size() + 64);
    size_t pos = 0;
    while (pos < prompt.size()) {
        size_t idx = 0;
        size_t plen = 0;
        const size_t found = inkling_find_next_placeholder(prompt, pos, prompt.size(), prefix, 'T', text_nonces.size(), idx, plen);
        if (found == std::string::npos) {
            break;
        }
        out.append(prompt, pos, found - pos);
        out.append(text_nonces[idx]);
        pos = found + plen;
    }
    out.append(prompt, pos, std::string::npos);
    prompt = std::move(out);
}

void inkling_finalize_media_prompt(std::string & prompt, const autoparser::generation_params & inputs) {
    if (!inputs.media_nonces.empty()) {
        inkling_split_media(prompt, inputs.inkling_nonce_prefix, inputs.media_nonces);
    }
    if (!inputs.inkling_text_nonces.empty()) {
        inkling_restore_text_nonces(prompt, inputs.inkling_nonce_prefix, inputs.inkling_text_nonces);
    }
}

// Inkling 1 and 2 - the assistant turn is a list of blocks, all closed by <|end_message|>:
//   <|message_model|><|content_thinking|>...<|end_message|>
//   <|message_model|><|content_text|>...<|end_message|>
//   <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
common_chat_params common_chat_params_init_inkling(const common_chat_template &          tmpl,
                                                   const autoparser::generation_params & inputs) {
    common_chat_params data;

    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs);
    data.generation_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking = true;

    inkling_finalize_media_prompt(data.prompt, inputs);

    const std::string HEADER    = "<|message_model|>";
    const std::string THINK     = "<|content_thinking|>";
    const std::string TEXT      = "<|content_text|>";
    const std::string TOOL_JSON = "<|content_invoke_tool_json|>";
    const std::string END       = "<|end_message|>";

    data.preserved_tokens = { HEADER, THINK, TEXT, TOOL_JSON, END };

    data.thinking_start_tag = THINK;
    data.thinking_end_tags  = { END };

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, HEADER               },
        { COMMON_CHAT_ROLE_USER,      "<|message_user|>"   },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|message_system|>" },
        { COMMON_CHAT_ROLE_TOOL,      "<|message_tool|>"   },
    };

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt.clear();
        if (!msg.reasoning_content.empty()) {
            data.generation_prompt = HEADER + THINK + msg.reasoning_content;
        }
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            if (!data.generation_prompt.empty()) {
                data.generation_prompt += END;
            }
            data.generation_prompt += HEADER + TEXT + msg.render_content();
        }

        data.prompt += data.generation_prompt;
    }

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = !inputs.json_schema.is_null() && inputs.json_schema.is_object();
    auto use_tools           = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;

    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto header = p.literal(HEADER);
        auto end    = p.literal(END);

        auto think    = p.literal(THINK);
        auto thinking = p.rule("thinking", extract_reasoning ? think + p.reasoning(p.until(END)) + end :
                                                               p.atomic(p.content(think)) + p.content(p.until(END) + end));
        auto text     = p.rule("text", p.literal(TEXT) + p.content(p.until(END)) + end);

        if (has_response_format) {
            auto response_format = p.rule("response-format", p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)));
            return p.zero_or_more(header + thinking) + header + p.literal(TEXT) + response_format + end;
        }

        auto blocks = p.zero_or_more(header + (thinking | text));

        if (!use_tools) {
            return blocks;
        }

        // the call takes the name in the JSON, paired with each declared tool's argument schema
        auto tool_json = p.literal(TOOL_JSON);
        auto tool_choice      = p.choice();
        auto tool_body_choice = p.choice();
        size_t tool_index = 0;
        foreach_function(inputs.tools, [&](const json & tool) {
            const auto & function = tool.at("function");
            std::string  name     = function.at("name");
            std::string  quoted   = json(name).dump();
            const auto   params   = common_chat_tool_parameters(function);
            const std::string idx = std::to_string(tool_index++);

            // The research model does not generate a tool name before the tool call token
            auto json_name = p.literal(quoted.substr(1, quoted.size() - 2));
            auto args      = p.tool_args(p.schema(p.json_object(), "tool-" + idx + "-schema", params));
            auto body      = p.tool_open(p.literal("{"))
                          << p.json_member("name", p.literal("\"") + p.tool_name(json_name) + p.literal("\"")) << p.literal(",")
                          << p.json_member("args", args) << p.tool_close(p.literal("}")) + end;

            tool_body_choice |= p.rule("tool-body-" + idx, p.tool(body));
            tool_choice      |= p.rule("tool-" + idx, p.tool(p.optional(p.literal(name)) + tool_json + body));
        });

        if (inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
            auto calls = inputs.parallel_tool_calls ? tool_choice + p.zero_or_more(header + tool_choice) : tool_choice;
            return blocks + header + calls;
        }

        auto name  = p.until(TOOL_JSON);
        auto more  = inputs.parallel_tool_calls ? p.zero_or_more(header + tool_choice) : p.eps();
        auto calls = header + name + p.trigger_rule("tool-calls", tool_json + tool_body_choice + more);

        return blocks + p.optional(calls);
    });

    data.parser = parser.save();

    if (has_response_format || use_tools) {
        data.grammar_lazy = !has_response_format && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO;
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder, data.grammar_lazy);
        });

        if (data.grammar_lazy) {
            data.grammar_triggers = {
                { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, TOOL_JSON },
            };
        }
    }

    return data;
}
