
DATA_ROOT ?= /data
TEST_PATH ?= tests/

reponame := $(shell basename "$(CURDIR)")
docker_image_name := jean-openlm
WANDB_DOCKER := $(docker_image_name)
S3_BUCKET_NAME := s3://tri-ml-datasets/openlm/data
REGION ?= us-east-1

DOCKER_OPTS := --rm
DOCKER_OPTS += --shm-size 1G
DOCKER_OPTS += --ipc=host --network=host --pid=host --privileged
DOCKER_OPTS += -e WANDB_API_KEY -e WANDB_DOCKER
DOCKER_OPTS += -e CUDNN_INCLUDE_DIR -e CUDNN_LIBRARY


.PHONY: help
help:
	@echo "Usage: make TARGET optional_target_arg=something"
	@echo "Available targets:"
	@echo "  docker_build	  Build custom Docker image"
	@echo "  docker_interactive	  Run an interactive docker container"
	@echo "  docker_interactive_sm	  Run an interactive docker container with the SageMaker image"

.PHONY: docker_build
docker_build:
	AWS_PROFILE=ml AWS_DEFAULT_REGION=us-east-1 docker login
	AWS_PROFILE=ml AWS_DEFAULT_REGION=us-east-1 docker build -f Dockerfile -t $(docker_image_name):latest .

.PHONY: docker_interactive
docker_interactive:
	docker run -it $(DOCKER_OPTS) -v $(HOME)/.aws:/root/.aws -v .:/opt/ml/code/ --gpus all --name $(reponame) $(docker_image_name) bash

.PHONY: docker_interactive_sm
docker_interactive_sm:
	docker run -it $(DOCKER_OPTS) -v $(HOME)/.aws:/root/.aws -v .:/opt/ml/code/ --gpus all --name $(reponame) 124224456861.dkr.ecr.us-east-1.amazonaws.com/openlm_jean bash

.PHONY: docker_build_sm
docker_build_sm:
	account=$$(aws sts get-caller-identity --query Account --output text) && \
	echo $$account; \
	fullname=$$account.dkr.ecr.$(REGION).amazonaws.com/$(docker_image_name):latest; \
	echo $$fullname; \
	aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 763104351884.dkr.ecr.us-east-1.amazonaws.com ; \
	DOCKER_BUILDKIT=1 docker build -f Dockerfile -t ${docker_image_name} . ; \
	aws ecr create-repository --repository-name ${fullname} > /dev/null || true ; \
	aws ecr get-login-password --region $(REGION) | docker login --username AWS --password-stdin ${fullname} ; \
	docker tag ${docker_image_name} ${fullname} ; \
	docker push ${fullname}

.PHONY: docker_update_sm
docker_update_sm:
	account=$$(aws sts get-caller-identity --query Account --output text) && \
	echo $$account; \
	fullname=$$account.dkr.ecr.$(REGION).amazonaws.com/$(docker_image_name):latest; \
	echo $$fullname; \
	DOCKER_BUILDKIT=1 docker build -f update.dockerfile \
	--build-arg BASE_DOCKER=${docker_image_name} \
	-t ${docker_image_name} .
	docker tag ${docker_image_name} ${fullname}
	docker push ${fullname}


