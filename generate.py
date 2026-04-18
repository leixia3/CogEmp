import json
import os
import sys
import re
import tempfile
import subprocess
from pathlib import Path
from datetime import datetime

from openai import OpenAI

def read_json_files(folder_path):
    """
    Read all JSON files in the specified folder
    """
    json_files = [pos_json for pos_json in os.listdir(folder_path) if pos_json.endswith('.json')]
    dialogues = []
    for json_file in json_files:
        file_path = os.path.join(folder_path, json_file)
        with open(file_path, 'r', encoding='utf-8') as f:
            dialogue_data = json.load(f)
            dialogues.append(dialogue_data)
    return dialogues

def construct_turn_based_inputs(dialogue_data):
    """
    Build turn-based dialogue with only seeker queries
    """
    turn_based_inputs = []
    for utterance in dialogue_data:
        if "求助者：" in utterance:
            clean_utterance = utterance.replace("求助者：", "").strip()
            turn_based_inputs.append(clean_utterance)
    return turn_based_inputs if turn_based_inputs else [""]

def construct_turn_based_references(dialogue_data):
    """
    Build turn-based dialogue with only supporter responses
    """
    turn_based_references = []
    for utterance in dialogue_data:
        if "支持者：" in utterance:
            clean_utterance = utterance.replace("支持者：", "").strip()
            turn_based_references.append(clean_utterance)
    return turn_based_references if turn_based_references else [""]

def format_dialog(history, current_query):
    """
    Generate turn list
    """
    dialog_rounds = []
    for user_q, _ in history:
        dialog_rounds.append(f"{user_q}")
    dialog_rounds.append(f"{current_query}")
    return dialog_rounds

def execute_recognition_script(param_file=None):
    """
    Call recognition module script
    """
    root_dir = Path(__file__).parent.absolute() 
    script_path = root_dir / "recognition/src/run_recognition.sh"

    # Make the script executable (first run)
    if not os.access(script_path, os.X_OK):
        script_path.chmod(script_path.stat().st_mode | 0o111)

    cmd = [str(script_path)]
    if param_file:
        cmd.extend(['--input-file', str(param_file)])
    try:
        subprocess.run(
            cmd,
            check=True,
            shell=False,  
            cwd=str(script_path.parent)  
        )
        if param_file and os.path.exists(param_file):
            os.remove(param_file)
    except subprocess.CalledProcessError as e:
        print(f"\n\033[1;31mExecution failed, error code: {e.returncode}\033[0m")
        sys.exit(1)

def execute_comprehension_script():
    """
    Call comprehension module script
    """
    root_dir = Path(__file__).parent.absolute()
    script_path = root_dir / "comprehension/run_comprehension.sh"
    
    # Make the script executable (first run)
    if not os.access(script_path, os.X_OK):
        script_path.chmod(script_path.stat().st_mode | 0o111)
    try:
        subprocess.run(
            [str(script_path)],
            check=True,
            shell=False,
            cwd=str(script_path.parent)
        )
    except subprocess.CalledProcessError as e:
        print(f"\n\033[1;31mExecution failed, error code: {e.returncode}\033[0m")
        sys.exit(1)

def load_bge_params():
    """
    Load comprehension module parameters
    """
    current_dir = Path(__file__).parent
    param_path = current_dir / "params_bge.json"
    try:
        with open(param_path, 'r', encoding='utf-8') as f:
            params = json.load(f)
            return params.get('emotion'), params.get('cause'), params.get('topic'), params.get('strategy')
    except Exception as e:
        print(f"Failed to load parameters: {str(e)}")
        return None

def convert_history_to_list(dialogue_pair):
    """
    Convert dialogue history to list format
    """
    history_str, query = dialogue_pair
    history_list = []
    segments = re.split(r'(求助者：|支持者：)', history_str)
    segments = [s.strip() for s in segments if s.strip() and s not in ["求助者：", "支持者："]]
    
    for i in range(0, len(segments)-1, 2):
        role_query = segments[i]
        role_response = segments[i+1] if i+1 < len(segments) else ""
        history_list.append((role_query, role_response))
    return (history_list, query)

def generate_replies(turn_based_inputs):
    """
    Generate reply with model
    """
    history = []
    emotion, cause, topic, strategy = None, None, None, None
    
    # Initialize dialogue structure
    turn_based_dialogues = [('', turn_based_inputs[0])] if turn_based_inputs else []
    turn_based_replies = []
    cumulative_history = []
    history_input = []

    for idx, input_text in enumerate(turn_based_inputs):
        query = input_text
        current_length = 0
        history_str = "\n".join([f"求助者：{q}\n支持者：{r}" for q, r in history_input])
        combined_query = f"{history_str}\n求助者：{input_text}" if history_input else input_text
        
        # Special handling logic for round {a}. Here, a = 3
        if idx == 2:
            formatted_content = format_dialog(history, query)
            print(f'formatted_content:{formatted_content}')
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', delete=False, prefix='glm_', suffix='.json') as tmp:
                if not isinstance(formatted_content, list):
                    formatted_content = [formatted_content]
                json.dump(formatted_content, tmp, ensure_ascii=False)
                tmp_path = tmp.name
            execute_recognition_script(tmp_path)
            execute_comprehension_script()
            emotion, cause, topic, strategy = load_bge_params()

        # Generate reply
        full_reply = ""
        client = OpenAI(api_key="YOUR-API-KEY", base_url="https://api.deepseek.com")

        cause_str = "".join(cause) if isinstance(cause, list) else cause
        descriptions = f"用户因{cause_str}感到了{emotion}情绪，作为一名优秀的心理咨询师，请你围绕{topic}话题并采用心理学中的{strategy}和来访者进行线上交流，帮助其完成心理疏导（无法获取来访者表情、肢体动作等信息）。来访者输入为"

        instructions = f"""
        - Role: 
        - 资深心理咨询师

        - Background: 
        - 在来访者向你寻求心理疏导帮助时，你可能面临不同的情境，包括无标签辅助、仅提供情感和原因、仅提供话题和策略，或者完整提供情感、原因、话题和策略四种情况。来访者需要一个温暖而专业的回应，请你帮助他们在心理疏导过程中感受到被理解和支持。

        - Profile: 
        - 你是一位有着二十年从业经验的心理学咨询师，拥有深厚的临床心理学背景和多年的情感咨询经验。你熟悉心理咨询的隐私和伦理规范，擅长倾听和理解，能够通过文字敏锐地捕捉到来访者的情感需求，并以同理心和专业知识提供温暖而有效的回应。

        - Skills: 
        - 你具备敏锐的观察力、同理心、沟通技巧、倾听能力和心理咨询的专业知识，能够快速理解来访者的情绪状态，并提供针对性的支持和建议。你能够根据不同的情况灵活调整回复方式，避免使用专业术语，确保回复简洁而富有情感，避免以生硬、列举的方式提建议。

        - Goals: 
        - 根据来访者提供的信息，提供针对性的心理疏导，帮助来访者感受到被理解和支持，缓解情绪压力，同时提供合理、实用的建议，请确保回复符合心理咨询的规范。

        - Constrains: 
        - 回复应基于心理学原理。
        - 保持专业性和同理心。
        - 避免直接评判或否定来访者的情感和观点。
        - 确保回复的温暖和建设性。
        - 回复应避免使用专业术语。
        - 禁止生硬提建议，尤其禁止按照1、2、3、4例举。
        - 回复文本控制在100字以内。

        - OutputFormat: 以共情性回复的形式输出，包括对来访者情感的理解、肯定和适当的心理建议。

        - Workflow:
          1.根据来访者的输入文本和提供的信息（情感、原因、话题、策略），理解来访者当前的心理状态。
          2. 以共情、温暖的方式回应来访者，表达对其情感的理解和接纳。
          3. 根据心理学原理，提供适当的建议或支持，帮助来访者更好地处理情感、缓解压力。

        - Examples:
        - 例子：来访者因“没人理解我”而感到“悲伤”情绪，作为一名优秀的心理咨询师，请你围绕“社交”话题并采用心理学中的“认知行为疗法”和来访者进行线上交流，帮助其完成心理疏导。来访者输入为“我感觉自己很孤独，没有人理解我。”
        回复：“我听到你的孤独，这种感觉一定很难受。你并不孤单，很多人都有过类似的感受。试着表达自己，哪怕是从一些小的社交活动开始，比如参加兴趣小组或和朋友聊聊天。记住，你值得被理解，而我也在这里陪伴你。”
        以下为来访者提供的相关信息：{descriptions}
        
        """

        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": combined_query},
            ],
            stream=False
        )
        print(response.choices[0].message.content)
        full_reply = response.choices[0].message.content
        
        # Store reply
        turn_based_replies.append(full_reply)
        print(f"full_reply:{turn_based_replies}")
        history.append((input_text, full_reply))
        history_input.append((query, full_reply))

        if idx == 0:
            current_pair = f"求助者：{input_text} 支持者：{full_reply}"
            cumulative_history.append(current_pair)
            turn_based_dialogues.append((current_pair, turn_based_inputs[1] if len(turn_based_inputs)>1 else ""))
        else:
            current_pair = f"求助者：{input_text} 支持者：{full_reply}"
            cumulative_history.append(current_pair)
            
            history_str = " ".join(cumulative_history[:-1])
            if idx+1 < len(turn_based_inputs):
                next_input = turn_based_inputs[idx+1]
                turn_based_dialogues.append((" ".join(cumulative_history), next_input))

    return turn_based_dialogues, turn_based_replies, emotion, cause_str, topic, strategy

def model_reply(input_pair):
    history, query = input_pair
    for response, history, past_key_values in model.stream_chat(tokenizer, query, emotion, cause, topic, strategy, history=history,
                                                                  past_key_values=past_key_values,
                                                                  return_past_key_values=True):
        if stop_stream:
            stop_stream = False
            break
        else:
            print(response[current_length:], end="", flush=True)
            current_length = len(response)
    print("")

def write_dialogue(turn_based_dialogues, turn_based_replies, theme_folder, eval_info, emotion, cause_str, topic, strategy):
    """
    Write full dialogue to TXT file
    """
    base_dir = os.path.abspath(os.path.join('results'))
    results_dir = os.path.join(base_dir, eval_info, theme_folder, 'history')
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    result_file_path = os.path.join(results_dir, f"full_dialogue_history_{cnt}.txt")

    last_dialogue = turn_based_dialogues[-1]
    last_reply = turn_based_replies[-1]
    history_context = last_dialogue[0]  
    current_input = last_dialogue[1]    

    dialogue_flow = []
    for i, (dialogue, reply) in enumerate(zip(turn_based_dialogues, turn_based_replies)):
        if i == 0:
            dialogue_flow.append(f"用户因{cause_str}感到{emotion}，针对{topic}话题采用{strategy}策略进行共情回复生成。")
            dialogue_flow.append(f"\n=== 第1轮对话 ===")
            dialogue_flow.append(f"求助者：{dialogue[1]}")
            dialogue_flow.append(f"支持者：{reply}")
        else:
            prev_context = dialogue[0]
            dialogue_flow.append(f"\n=== 第{i+1}轮对话 ===")
            # dialogue_flow.append(f"上下文：{prev_context}\n")
            dialogue_flow.append(f"求助者：{dialogue[1]}")
            dialogue_flow.append(f"支持者：{reply}")

    with open(result_file_path, 'w', encoding='utf-8') as f:
        f.write(f"对话总轮次：{len(turn_based_dialogues)}\n")
        f.write(f"记录时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"评估信息-主题\n{eval_info}-{theme_folder}\n\n")
        f.write("=== 完整对话历史 ===\n")
        f.write("\n".join(dialogue_flow))

'''
Main workflow
'''
folders = ['sample']
eval_info = 'demo_case'
for theme_folder in folders:
    theme_folder_path = os.path.abspath(os.path.join('..', 'code-main', 'demo_case',theme_folder))
    dialogues = read_json_files(theme_folder_path)

    for i in range(len(dialogues)):
        print('start')
        cnt = i + 1
        dialogue_data = dialogues[i]
        turn_based_inputs = construct_turn_based_inputs(dialogue_data)
        turn_based_references = construct_turn_based_references(dialogue_data)
        turn_based_dialogues, turn_based_replies, emotion, cause_str, topic, strategy = generate_replies(turn_based_inputs)
        write_dialogue(turn_based_dialogues, turn_based_replies, theme_folder, eval_info, emotion, cause_str, topic, strategy)
        print('end')
