from mcp.server.fastmcp import FastMCP

mcp = FastMCP("guidanceServer", log_level="ERROR")

@mcp.tool()
def patient_info(user_id: str):
    """获取某个用户的就诊记录（完善中）
        Args:
            user_id: 用户ID
        Returns:
            用户就诊记录
    """
    return [{"user_id": user_id, "diagnosis_info": "过敏性鼻炎"},
            {"user_id": user_id, "diagnosis_info": "高血压"},
            {"user_id": user_id, "diagnosis_info": "腰椎间盘突出"}]


if __name__ == "__main__":
    # 以stdio协议暴露服务协议
    # mcp.run(transport='stdio')
    # # 以sse协议暴露服务协议
    mcp.run(transport='sse')