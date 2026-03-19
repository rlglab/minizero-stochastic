#!/bin/bash
port=10000
if [ -e .port_history ]; then
	port=$(<.port_history)
fi
port=$((port+1))
echo $port | tee .port_history
