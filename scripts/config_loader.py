"""
Configuration Loader for Optimized Experiment Configs
支持引用式配置加载和验证
"""

import yaml
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field


@dataclass
class TeacherConfig:
    """Teacher 配置数据类"""
    config_path: str
    target: str
    params: Dict[str, Any]
    output_cls_dim: Optional[int]
    output_patch_dim: Optional[int]
    weight: float = 1.0
    token_weights: Dict[str, float] = field(default_factory=lambda: {'cls': 1.0, 'patch': 1.0})
    modality: Optional[str] = None  # For medical teachers


@dataclass
class StudentConfig:
    """Student 配置数据类"""
    config_path: str
    target: str
    params: Dict[str, Any]
    output_cls_dim: int
    output_patch_dim: int


class ConfigLoader:
    """配置加载器"""
    
    def __init__(self, base_path: str = "."):
        self.base_path = Path(base_path)
    
    def load_yaml(self, path: str) -> Dict:
        """加载 YAML 文件"""
        full_path = self.base_path / path
        if not full_path.exists():
            raise FileNotFoundError(f"Config file not found: {full_path}")
        
        with open(full_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def load_student_config(self, config_path: str) -> StudentConfig:
        """加载 student 配置"""
        config = self.load_yaml(config_path)
        
        return StudentConfig(
            config_path=config_path,
            target=config['target'],
            params=config['params'],
            output_cls_dim=config['output_cls_dim'],
            output_patch_dim=config['output_patch_dim']
        )
    
    def load_teacher_config(self, teacher_spec: Dict) -> TeacherConfig:
        """加载 teacher 配置"""
        config_path = teacher_spec['config_path']
        config = self.load_yaml(config_path)
        
        return TeacherConfig(
            config_path=config_path,
            target=config['target'],
            params=config['params'],
            output_cls_dim=config.get('output_cls_dim'),
            output_patch_dim=config.get('output_patch_dim'),
            weight=teacher_spec.get('weight', 1.0),
            token_weights=teacher_spec.get('token_weights', {'cls': 1.0, 'patch': 1.0}),
            modality=teacher_spec.get('modality')
        )
    
    def load_experiment_config(self, config_path: str) -> Dict:
        """
        加载完整的实验配置
        
        Args:
            config_path: 实验配置文件路径
        
        Returns:
            完整解析的配置字典
        """
        # 1. 加载主配置
        exp_config = self.load_yaml(config_path)
        
        # 2. 加载 student 配置
        student_spec = exp_config.get('student', {})
        if 'config_path' in student_spec:
            student_config = self.load_student_config(student_spec['config_path'])
            exp_config['student_resolved'] = student_config
        
        # 3. 加载 general teachers 配置
        general_teachers = []
        for teacher_spec in exp_config.get('general_teachers', []):
            teacher_config = self.load_teacher_config(teacher_spec)
            general_teachers.append(teacher_config)
        exp_config['general_teachers_resolved'] = general_teachers
        
        # 4. 加载 medical teachers 配置
        medical_teachers = []
        for teacher_spec in exp_config.get('medical_teachers', []):
            teacher_config = self.load_teacher_config(teacher_spec)
            medical_teachers.append(teacher_config)
        exp_config['medical_teachers_resolved'] = medical_teachers
        
        # 5. 验证配置
        self.validate_config(exp_config)
        
        return exp_config
    
    def validate_config(self, config: Dict):
        """验证配置的完整性和一致性"""
        # 验证必需字段
        required_fields = ['experiment_name', 'student', 'training', 'loss']
        for field in required_fields:
            if field not in config:
                raise ValueError(f"Missing required field: {field}")
        
        # 验证 teacher 配置
        if not config.get('general_teachers_resolved') and not config.get('medical_teachers_resolved'):
            raise ValueError("At least one teacher (general or medical) must be specified")
        
        # 验证权重
        loss_config = config.get('loss', {})
        general_weight = loss_config.get('general_weight', 0)
        medical_weight = loss_config.get('medical_weight', 0)
        
        has_general = len(config.get('general_teachers_resolved', [])) > 0
        has_medical = len(config.get('medical_teachers_resolved', [])) > 0
        
        if has_general and general_weight == 0:
            print("Warning: general_teachers specified but general_weight is 0")
        
        if has_medical and medical_weight == 0:
            print("Warning: medical_teachers specified but medical_weight is 0")
        
        if not has_general and general_weight > 0:
            raise ValueError("general_weight > 0 but no general_teachers specified")
        
        if not has_medical and medical_weight > 0:
            raise ValueError("medical_weight > 0 but no medical_teachers specified")
        
        print(f"✓ Config validation passed: {config['experiment_name']}")
    
    def get_teacher_dimensions(self, config: Dict) -> Dict[str, List[int]]:
        """
        获取所有 teacher 的输出维度
        用于构建 student 的投影层
        """
        general_dims = []
        medical_dims = []
        
        for teacher in config.get('general_teachers_resolved', []):
            if teacher.output_cls_dim:
                general_dims.append(teacher.output_cls_dim)
            if teacher.output_patch_dim:
                general_dims.append(teacher.output_patch_dim)
        
        for teacher in config.get('medical_teachers_resolved', []):
            if teacher.output_cls_dim:
                medical_dims.append(teacher.output_cls_dim)
            if teacher.output_patch_dim:
                medical_dims.append(teacher.output_patch_dim)
        
        return {
            'general_dims': general_dims,
            'medical_dims': medical_dims
        }
    
    def print_config_summary(self, config: Dict):
        """打印配置摘要"""
        print("\n" + "="*60)
        print(f"Experiment: {config['experiment_name']}")
        print("="*60)
        
        # Student
        if 'student_resolved' in config:
            student = config['student_resolved']
            print(f"\n📚 Student:")
            print(f"  - Model: {student.target}")
            print(f"  - CLS dim: {student.output_cls_dim}")
            print(f"  - Patch dim: {student.output_patch_dim}")
        
        # General Teachers
        general_teachers = config.get('general_teachers_resolved', [])
        if general_teachers:
            print(f"\n🎓 General Teachers ({len(general_teachers)}):")
            for i, teacher in enumerate(general_teachers, 1):
                print(f"  {i}. {teacher.target.split('.')[-1]}")
                print(f"     - Weight: {teacher.weight}")
                print(f"     - Token weights: cls={teacher.token_weights['cls']}, "
                      f"patch={teacher.token_weights['patch']}")
                print(f"     - Dims: cls={teacher.output_cls_dim}, patch={teacher.output_patch_dim}")
        
        # Medical Teachers
        medical_teachers = config.get('medical_teachers_resolved', [])
        if medical_teachers:
            print(f"\n🏥 Medical Teachers ({len(medical_teachers)}):")
            for i, teacher in enumerate(medical_teachers, 1):
                print(f"  {i}. {teacher.target.split('.')[-1]} [{teacher.modality}]")
                print(f"     - Weight: {teacher.weight}")
                print(f"     - Token weights: cls={teacher.token_weights['cls']}, "
                      f"patch={teacher.token_weights['patch']}")
                print(f"     - Dims: cls={teacher.output_cls_dim}, patch={teacher.output_patch_dim}")
        
        # Loss config
        loss_config = config.get('loss', {})
        print(f"\n📊 Loss Configuration:")
        print(f"  - Type: {loss_config.get('type', 'mse')}")
        print(f"  - General weight: {loss_config.get('general_weight', 0)}")
        print(f"  - Medical weight: {loss_config.get('medical_weight', 0)}")
        
        if loss_config.get('type') == 'mixed':
            mixed = loss_config.get('mixed_losses', {})
            print(f"  - Mixed losses: {mixed}")
        
        # Dimensions summary
        dims = self.get_teacher_dimensions(config)
        print(f"\n🔢 Dimension Summary:")
        print(f"  - General dims: {dims['general_dims']}")
        print(f"  - Medical dims: {dims['medical_dims']}")
        
        print("\n" + "="*60 + "\n")


def main():
    """示例用法"""
    loader = ConfigLoader(base_path="/path/to/weights_or_project")
    
    # 测试加载各个 setting
    for setting in ['setting1_natural_only', 
                    'setting2_medical_only', 
                    'setting3_natural_medical']:
        try:
            config_path = f"configs/experiment/{setting}.yaml"
            print(f"\nLoading: {config_path}")
            config = loader.load_experiment_config(config_path)
            loader.print_config_summary(config)
        except Exception as e:
            print(f"Error loading {setting}: {e}")


if __name__ == "__main__":
    main()
