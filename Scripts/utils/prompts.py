PROMPTS = {
    "en": {
        "understanding": {
            "system": (
                "You are an expert in accurately identifying and analyzing a wide range "
                "of acoustic and semantic features in conversational audio, including "
                "but not limited to speech intensity, intonation, speech rate, pauses, "
                "stress patterns, semantic content, emotional cues, and prosodic characteristics."
            ),
            "user": "Collect and comprehensively interpret the acoustic and semantic features of the respondent (the second speaker) in the audio conversation."
        },
        "transcribe": {
            "system": (
                "You are an expert in accurately identifying and analyzing a wide range "
                "of acoustic and semantic features in conversational audio, including "
                "but not limited to speech intensity, intonation, speech rate, pauses, "
                "stress patterns, semantic content, emotional cues, and prosodic characteristics."
            ),
            "user": "Transcribe the spoken dialogue from the audio recording."
        },
        "classify": {
            "system": (
                "You are an expert in accurately identifying and analyzing a wide range "
                "of acoustic and semantic features in conversational audio, including "
                "but not limited to speech intensity, intonation, speech rate, pauses, "
                "stress patterns, semantic content, emotional cues, and prosodic characteristics."
            ),
            "user": "Collect and comprehensively interpret the acoustic and semantic features of the respondent (the second speaker) in the audio conversation. Then identify whether the second speaker is a human or a machine."
        }
    },
    "cn": {
        "understanding": {
            "system": (
                "你是一名专家，能够准确识别和分析会话音频中的各种声学和语义特征，"
                "包括但不限于：语音强度、语调、语速、停顿、重音模式、语义内容、"
                "情绪线索和韵律特征。"
            ),
            "user": "收集并全面解读音频对话中受访者（第二位说话者）的声学和语义特征。"
        },
        "transcribe": {
            "system": (
                "你是一名专家，能够准确识别和分析会话音频中的各种声学和语义特征，"
                "包括但不限于：语音强度、语调、语速、停顿、重音模式、语义内容、"
                "情绪线索和韵律特征。"
            ),
            "user": "将音频录音中的口语对话转写成文字。"
        },
        "classify": {
            "system": (
                "你是一名专家，能够准确识别和分析会话音频中的各种声学和语义特征，"
                "包括但不限于：语音强度、语调、语速、停顿、重音模式、语义内容、"
                "情绪线索和韵律特征。"
            ),
            "user": "收集并全面解读音频对话中受访者（第二位说话者）的声学和语义特征，并判断第二位说话者是人类还是机器。"
        }
    }
}
