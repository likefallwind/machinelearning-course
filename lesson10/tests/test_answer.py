import subprocess
import sys
import re
from pathlib import Path

def test_answer_script():
    # 获取项目根目录（tests 的上一级）
    project_root = Path(__file__).parent.parent
    script_path = project_root / 'answer' / 'main.py'
    
    # 运行 answer/main.py
    result = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        cwd=str(project_root)
    )
    
    # 检查脚本是否成功运行
    assert result.returncode == 0, f"脚本运行失败，错误信息: {result.stderr}"
    
    output = result.stdout
    print("脚本输出:")
    print(output)
    
    # 检查是否包含关键字
    assert "Task 1" in output, "缺少 Task 1 输出"
    assert "Task 2" in output, "缺少 Task 2 输出"
    assert "Task 3" in output, "缺少 Task 3 输出"
    assert "Task 4" in output, "缺少 Task 4 输出"
    assert "模型评估" in output, "缺少模型评估输出"
    
    # 检查最佳交叉验证得分是否 >= 0.9
    match = re.search(r'最佳交叉验证得分:\s+([\d.]+)', output)
    assert match, "未找到最佳交叉验证得分"
    best_score = float(match.group(1))
    assert best_score >= 0.9, f"最佳交叉验证得分 {best_score} 未达到 0.9"
    
    # 检查测试集准确率是否输出
    match = re.search(r'测试集准确率:\s+([\d.]+)', output)
    assert match, "未找到测试集准确率"
    accuracy = float(match.group(1))
    assert 0.0 <= accuracy <= 1.0, f"测试集准确率 {accuracy} 不在合理范围内"
    
    print("所有测试通过！")

if __name__ == '__main__':
    test_answer_script()